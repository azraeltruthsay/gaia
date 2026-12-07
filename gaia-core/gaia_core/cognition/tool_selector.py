"""
Tool Selector Module

Responsible for:
1. Determining if a request needs MCP tool usage
2. Selecting the appropriate tool with low-temperature generation
3. Extracting structured parameters
4. Providing confidence scores for review

This module is part of the GCP Tool Routing System.
"""

import logging
import json
import re
from typing import Dict, Any, List, Optional, Tuple

from gaia_common.protocols.cognition_packet import (
    CognitionPacket, SelectedTool, ToolRoutingState, DataField, Sketchpad
)

logger = logging.getLogger("GAIA.ToolSelector")

# ── Guided decoding JSON schemas ─────────────────────────────────────────
# These are passed to vLLM's guided_json parameter to guarantee structurally
# valid JSON output from the model.  The schemas are intentionally kept flat
# (no $ref, no oneOf) because xgrammar works best with simple schemas.

_TOOL_REVIEW_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "approved": {"type": "boolean"},
        "confidence": {"type": "number"},
        "reasoning": {"type": "string"},
    },
    "required": ["approved", "confidence", "reasoning"],
    "additionalProperties": False,
}

_TOOL_SELECT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "selected_tool": {"type": "string"},
        "params": {"type": "string"},
        "reasoning": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["selected_tool", "params", "reasoning", "confidence"],
    "additionalProperties": False,
}


def _structured_json_kwargs(model: Any, schema: Dict[str, Any]) -> Dict[str, Any]:
    """Return the kwargs needed to enable structured JSON output for *model*.

    Supports two backends:
      - VLLMRemoteModel → ``guided_json=<schema>``
      - llama_cpp Llama → ``response_format={"type": "json_object", "schema": <schema>}``

    Returns an empty dict if the model type is unrecognised (graceful no-op).
    """
    model_type = type(model).__name__
    if model_type == "VLLMRemoteModel":
        return {"guided_json": schema}
    if model_type == "Llama":
        return {"response_format": {"type": "json_object", "schema": schema}}
    return {}


# ── Tool catalog ─────────────────────────────────────────────────────────
# Auto-generated from gaia_common.utils.tools_registry.TOOLS (the single
# source of truth for MCP tool schemas).  Internal tools that are handled
# directly by _execute_mcp_tool (not dispatched via JSON-RPC) are added
# separately below.
#
# The flat format expected by _build_tool_catalog():
#   { "tool_name": { "description": str, "params": [str, ...],
#                     "param_descriptions": {str: str}, "requires_approval": bool } }

from gaia_common.utils.tools_registry import TOOLS as _REGISTRY_TOOLS
from gaia_core.cognition import outcome_ledger


_LLM_CONFIDENCE_CAP = 0.85


def _invalid_selection(tool: str, params: Dict[str, Any]) -> str:
    """Why an LLM pick can't run ("" when it can): a domain tool needs a known
    action; otherwise the name must be a registered tool."""
    try:
        from gaia_common.utils.domain_tools import DOMAIN_TOOLS, DOMAIN_ACTIONS, validate_domain_call
    except ImportError:
        return "" if tool in AVAILABLE_TOOLS else f"unknown tool '{tool}'"
    if tool in DOMAIN_TOOLS or tool in DOMAIN_ACTIONS:
        try:
            validate_domain_call(tool, str(params.get("action", "")))
            return ""
        except ValueError as e:
            return str(e)[:200]
    return "" if tool in AVAILABLE_TOOLS else f"unknown tool '{tool}'"


def _parse_params(text: str) -> Dict[str, Any]:
    """The selector's params, written as JSON inside a JSON string. Core
    sometimes drops the closing brace of that inner object ('{"action":
    "post", "channel": "general", "message": "hi"'), and the pick was thrown
    away as an invalid tool (2026-12-03); close what was left open."""
    if not text:
        return {}
    try:
        out = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        out = None
        s = text.rstrip()
        missing = s.count("{") - s.count("}")
        if s.startswith("{") and 0 < missing <= 2:
            try:
                out = json.loads(s + "}" * missing)
            except (json.JSONDecodeError, TypeError):
                out = None
        if out is None:
            logger.warning("Failed to parse params string as JSON: %s", text[:100])
            return {}
    return out if isinstance(out, dict) else {}


def is_read_only(tool: str, params: Dict[str, Any]) -> bool:
    """Whether a pick only reads: a domain action anyone may use (T1) that
    isn't marked `writes`. Unknown or legacy names count as not read-only.

    rdq1.7 (2026-12-03): such picks skip the LLM review. It cost ~1 s and
    gave different verdicts on identical picks; nothing it guarded here
    changes anything, and authority tiers in gaia-mcp gate what does."""
    try:
        from gaia_common.utils.domain_tools import DOMAIN_TOOLS, _canonical, authority_of
    except ImportError:
        return False
    action = _canonical(tool, str((params or {}).get("action", ""))) if tool in DOMAIN_TOOLS else None
    if action is None:
        return False
    spec = DOMAIN_TOOLS[tool]["actions"][action]
    return not spec.get("writes") and authority_of(tool, action) == "T1"


def is_gated(tool: str, params: Dict[str, Any]) -> bool:
    """Whether gaia-mcp's authority gate stands between the pick and its
    effect (T2 and up): approval, Azrael's code, or a refusal.

    2026-12-06: such picks skip the LLM review too. Asked to add AccuWeather
    to her sites, she picked web(allowlist) (trust_domain, T3) and the review
    vetoed it for an 'or_allowlist tool' that doesn't exist. Replayed 5 times
    each on live Core, the review passed the right pick 5 of 15 times and
    vetoed the wrong one (a file write) 0 of 5; the approval prompt shows
    Azrael the exact call."""
    try:
        from gaia_common.utils.domain_tools import DOMAIN_TOOLS, _canonical, authority_of
    except ImportError:
        return False
    action = _canonical(tool, str((params or {}).get("action", ""))) if tool in DOMAIN_TOOLS else None
    return action is not None and authority_of(tool, action) in ("T2", "T3", "T4")


def _ledger(packet: CognitionPacket, **fields: Any) -> None:
    """One tool_selection record in the outcome ledger (gjuh.2)."""
    try:
        outcome_ledger.record(
            "tool_selection", packet.header.session_id, packet.header.packet_id,
            intent=getattr(packet.intent, "user_intent", "") or "",
            request=outcome_ledger.clip(getattr(getattr(packet, "content", None), "original_prompt", "") or ""), **fields)
    except Exception:
        logger.debug("Tool selector: ledger record failed (non-fatal)", exc_info=True)

# Tools requiring approval (mirrors gaia-mcp SENSITIVE_TOOLS)
_SENSITIVE_TOOLS = {"ai_write", "write_file", "run_shell", "memory_rebuild_index"}


def _registry_to_catalog(registry: Dict[str, Any]) -> Dict[str, Any]:
    """Convert tools_registry.TOOLS schema format into the flat format
    used by the tool selector prompt."""
    catalog: Dict[str, Any] = {}
    for name, schema in registry.items():
        params_schema = schema.get("params", {})
        props = params_schema.get("properties", {}) if isinstance(params_schema, dict) else {}
        catalog[name] = {
            "description": schema.get("description", ""),
            "params": list(props.keys()),
            "param_descriptions": {
                k: v.get("description", "") for k, v in props.items()
            },
            "requires_approval": name in _SENSITIVE_TOOLS,
        }
    return catalog


# Merged catalog from registry tools.
# Legacy aliases (ai.read, ai.write, ai.execute, embedding.query) removed —
# use canonical MCP names (read_file, write_file, run_shell, memory_query).
AVAILABLE_TOOLS: Dict[str, Any] = _registry_to_catalog(_REGISTRY_TOOLS)

# Tools to show in the LLM selection prompt.  The full AVAILABLE_TOOLS
# catalog has 30+ entries — dumping all of them overwhelms a 3B model.
# This allowlist keeps the prompt focused on tools a user request would
# actually need.  Everything else still works via the JSON-RPC fallback
# if selected by name.
_PROMPT_TOOLS = {
    # File operations
    "read_file", "write_file",
    # Shell
    "run_shell",
    # Knowledge (Hierarchy of Truth: KG → Vector → Web)
    "kg_query", "kg_add", "kg_timeline",
    "memory_query", "find_relevant_documents", "query_knowledge",
    "web_search", "web_fetch",
    # Directory & file discovery
    "list_dir", "list_tree", "find_files",
    # Self-introspection
    "introspect_logs",
    # Tool discovery (for tools not in this list)
    "list_tools", "describe_tool",
}

# ── Timeout-protected Llama calls ────────────────────────────────────────
_LLAMA_TIMEOUT_S = 30  # seconds before falling back to unconstrained generation


def _llama_with_timeout(model, timeout_s: int = _LLAMA_TIMEOUT_S, **kwargs):
    """Run Llama.create_chat_completion with a timeout.

    llama-cpp's grammar-constrained generation can hang indefinitely on
    complex schemas.  This wrapper runs the call in a thread and enforces
    a time limit.  On timeout it raises TimeoutError so the caller can
    retry without grammar constraints.

    NOTE: We must NOT use ``with ThreadPoolExecutor`` because __exit__
    calls ``shutdown(wait=True)`` which blocks until the hung thread
    finishes — defeating the timeout entirely.  Instead we create the
    pool, grab the future, and on timeout call ``shutdown(wait=False)``
    so the caller is unblocked immediately.
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(model.create_chat_completion, **kwargs)
    try:
        result = future.result(timeout=timeout_s)
        pool.shutdown(wait=False)
        return result
    except FuturesTimeout:
        pool.shutdown(wait=False, cancel_futures=True)
        logger.warning("Llama structured JSON call timed out after %ds", timeout_s)
        raise TimeoutError(f"Llama call timed out after {timeout_s}s")


_TRUST_REQ_RE = re.compile(
    r"\b(?:add|put|include|whitelist|allowlist|trust)\b[^?!\n]{0,60}?\b(?:to|on|in|into)\s+(?:the\s+|your\s+|my\s+)?"
    r"(?:allow(?:ed)?[\s-]*(?:domains?|sites?|websites?)?[\s-]*(?:list)?|allowlist|whitelist|trusted\s+(?:domains?|sites?|list)|"
    r"(?:domains?|sites?|websites?)\s+(?:you(?:'re| are)\s+allowed|you\s+(?:can|may)\s+(?:fetch|read|use)))",
    re.I)
_DOMAIN_RE = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:com|org|net|gov|edu|io|co|us|uk|info|dev|ai))\b", re.I)
_NAMED_SITE_RE = re.compile(r"\b([A-Z][A-Za-z0-9]+)(?:'s)?\s+(?:domain|site|website)\b")


def _trust_domain_from(text: str) -> Optional[str]:
    """The domain asked for: a written one, else '<Name>.com' for "AccuWeather's
    domain" (the approval prompt shows it before anything changes)."""
    m = _DOMAIN_RE.search(text or "")
    if m:
        d = m.group(1).lower()
        return d[4:] if d.startswith("www.") else d
    m = _NAMED_SITE_RE.search(text or "")
    return f"{m.group(1).lower()}.com" if m else None


def _deterministic_tool_match(lowered: str, user_input: str = "") -> Optional[SelectedTool]:
    """
    Fast deterministic match for explicit tool requests.

    When the user clearly names a tool or action, skip the LLM and return
    the right tool immediately. Prevents hallucinated tool calls.
    """
    import re

    # Asked to add a site to the ones she may fetch: web(trust_domain), T3, so
    # Azrael's code approves the exact domain shown. "Please add AccuWeather's
    # domain to the allowed domain list" went to the browser and a made-up
    # manage(change_request) (web chat 2026-12-06).
    tm = _TRUST_REQ_RE.search(user_input or lowered)
    if tm:
        domain = _trust_domain_from(user_input or lowered)
        if domain:
            return SelectedTool(
                tool_name="web",
                params={"action": "trust_domain", "domain": domain, "reason": "asked in conversation to add it"},
                selection_reasoning="Asked to add a site to the allowlist",
                selection_confidence=0.9,
            )

    # Current-info / news / "do you know recent X" patterns — these need a
    # web search even though the user didn't explicitly say "search". Fires
    # BEFORE the explicit-search block so the question itself is the query.
    # NOTE: no bare "have you heard (about|of)" trigger here (GAIA_Project-ssgd)
    # — that's an ordinary conversational opener for ANY topic ("have you
    # heard of the Ship of Theseus?"), not a news signal. It used to force a
    # web search here, and when topic extraction found nothing (it only looks
    # for "about|on|regarding", not "of"), silently fell back to querying
    # "today's news headlines" — a philosophy question got answered with raw
    # news headlines. The recency-qualified patterns below ("have you heard
    # ANY recent news", etc. — see do-you-know-any-recent-news) still catch
    # genuine current-events phrasing.
    news_re = re.compile(
        r'\b(?:'
        r'(?:any|some|the|recent|latest|today\'?s|breaking)\s+news\b|'
        r'(?:current|recent|latest)\s+(?:events|news|happenings)\b|'
        r'what\'?s\s+(?:happening|going on|in the news|new)\b|'
        r'(?:news|info|information|details?|updates?)\s+(?:about|on)\s+\S+|'
        r'tell\s+me\s+about\s+(?:recent|today\'?s|the\s+latest)\b|'
        r'do\s+you\s+know\s+(?:any|about|of)\s+(?:recent|news|the\s+latest)\b'
        r')',
        re.IGNORECASE,
    )
    nm = news_re.search(lowered)
    if nm:
        # Topic extraction. Wordy questions ("do you know any recent news?")
        # match SEO spam if sent verbatim; pull out a focused query.
        # Priority:
        #  1. "about X" / "on X" / "regarding X" — explicit topic
        #  2. "news about X" / "info on X" — pre-keyword pattern
        #  3. Fall back to "today's news" — clean canonical query that
        #     mainstream news sites optimise for
        topic = None
        topic_m = re.search(r'\b(?:about|on|regarding)\s+(.+?)(?:[.?!]|$)', lowered)
        if topic_m:
            topic = topic_m.group(1).strip()
        if not topic:
            kw_m = re.search(r'\b(?:news|info|information|updates?|details?)\s+(?:about|on|regarding)\s+(.+?)(?:[.?!]|$)', lowered)
            if kw_m:
                topic = kw_m.group(1).strip()
        # Strip leading articles/quantifiers
        if topic:
            for prefix in ("any ", "some ", "the ", "a ", "an ", "recent ", "latest "):
                if topic.startswith(prefix):
                    topic = topic[len(prefix):]
            topic = topic.strip(" .?!")
        query = topic if topic else "today's news headlines"
        # Dated news, not encyclopedia pages: "latest news on fusion energy"
        # searched "fusion energy" and got Wikipedia's "As of 2025".
        recent = "d" if re.search(r"\btoday'?s?\b|\bbreaking\b", lowered) else "m"
        return SelectedTool(
            tool_name="web",
            params={"action": "search", "query": query, "recent": recent},
            selection_reasoning="Deterministic match: current-info / news request",
            selection_confidence=0.92,
        )

    # Web search — most common explicit tool request
    if any(p in lowered for p in ["web search", "search the web", "search online",
                                   "search the internet", "google ", "look it up"]):
        # Extract the search query — the SUBJECT of the request, not the tool instruction.
        # "GAIA, please recite Jabberwocky. Use your web search tool to find it."
        #   → query should be "Jabberwocky" (the subject), not "find it" (the action)
        #
        # Strategy: try to extract from explicit "search for X" patterns first.
        # If those don't match, extract the subject from the part of the message
        # BEFORE the tool instruction, stripping common prefixes.
        query = None

        # Pattern 1: explicit "search for X" after a trigger phrase
        for prefix in ["web search for ", "search the web for ", "search online for ",
                        "search the internet for ", "google "]:
            if prefix in lowered:
                query = lowered.split(prefix, 1)[1]
                break

        # Pattern 2: tool instruction is separate from the subject
        # "recite Jabberwocky. Use your web search tool to find it."
        # "recite Jabberwocky for me? If you're unsure, feel free to use the web search..."
        # → extract the subject from BEFORE the tool instruction clause
        if query is None:
            for tool_phrase in ["use your web search", "use the web search",
                                "use web search", "search for it", "look it up",
                                "feel free to use", "please feel free"]:
                if tool_phrase in lowered:
                    before = lowered.split(tool_phrase, 1)[0].strip().rstrip(".")
                    # Strip conditional clauses: "if you're unsure, ..." etc.
                    for conditional in ["if you're unsure", "if you are unsure",
                                        "if you don't know", "if you can't",
                                        "if you need to"]:
                        if conditional in before:
                            before = before.split(conditional, 1)[0].strip().rstrip(".,;")
                    if before:
                        query = before
                    else:
                        # "Look it up: what is the population of Reykjavik?"
                        # — the subject follows the instruction instead.
                        after = lowered.split(tool_phrase, 1)[1].strip(" :,.-—")
                        if len(after) >= 3:
                            query = after
                    break

        # Pattern 3: the trigger phrase is embedded in ordinary conversational
        # prose ("...it would probably be best to do a web search to learn
        # more."), so neither explicit pattern above matched. Rather than
        # handing the model's search tool the ENTIRE raw utterance — which
        # includes the speaker's own self-referential instruction to search —
        # drop whichever sentence(s) contain the trigger phrase and use
        # what's left (the actual subject matter) as the query.
        # (GAIA_Project-h34: a "search the web" aside inside a multi-sentence
        # explanation previously became the literal, verbatim search query.)
        if query is None:
            _sentences = re.split(r'(?<=[.?!])\s+', lowered)
            _trigger_phrases = ["web search", "search the web", "search online",
                                 "search the internet", "google ", "look it up"]
            _kept = [s for s in _sentences if not any(t in s for t in _trigger_phrases)]
            _candidate = " ".join(_kept).strip()
            # Only trust the trimmed candidate if real content remains —
            # otherwise the whole message WAS just the search request
            # ("please do a web search"), and the full text is genuinely
            # all we have.
            query = _candidate if len(_candidate) >= 3 else lowered

        # Clean up common prefixes (addressing, politeness) — apply repeatedly
        _changed = True
        while _changed:
            _changed = False
            for prefix in ["gaia, ", "gaia ", "please ", "can you ", "could you ",
                            "can you please ", "recite ", "find ", "tell me about ",
                            "read me ", "quote ", "reproduce ", "the poem "]:
                if query.startswith(prefix):
                    query = query[len(prefix):]
                    _changed = True

        # Clean up common suffixes — apply repeatedly
        _changed = True
        while _changed:
            _changed = False
            for suffix in [" and recite it", " and tell me", " and read it",
                           " and show me", " please", " for me", " for me?",
                           " if you can", " use your web search tool", ". use your",
                           "?"]:
                if query.endswith(suffix):
                    query = query[:-len(suffix)]
                    _changed = True

        query = query.strip().strip(".")
        if not query or len(query) < 3:
            query = lowered  # Last resort: use the whole thing

        return SelectedTool(
            tool_name="web",
            params={"action": "search", "query": query},
            selection_reasoning="Deterministic match: user explicitly requested web search",
            selection_confidence=0.95,
        )

    # File read — "read /path/to/file", "read the file /path …", "open /path".
    # kixf: only a path right after "read" matched; "Read the file /path and
    # tell me …" went to the LLM selector, which twice declined it (a made-up
    # knowledge(review); Prime's review at 0.42), and the turn fell back to a
    # raw preview that never answered. Filler words between verb and path are
    # allowed; a sentence's closing period is not part of the path. Matched on
    # the original text: paths are case-sensitive (COGNITIVE_ARCHITECTURE.md).
    path_match = re.search(
        r'\b(?:read|open|summari[sz]e|look\s+(?:at|over|through))\s+'
        r'(?:(?:the|this|that|my|me|file|doc|document|contents\s+of)\s+){0,3}(/[\w/._-]+)',
        user_input or lowered, re.IGNORECASE)
    if path_match:
        return SelectedTool(
            tool_name="file",
            params={"action": "read", "path": path_match.group(1).rstrip(".")},
            selection_reasoning="Deterministic match: explicit file read request",
            selection_confidence=0.95,
        )

    # File write — "create/write/save a [...] file at /path/... with [the] content[s]: <content>"
    # The 2B Operator model struggles to emit structured JSON for write requests
    # (multi-line content + escaping). Bypass it when the user gave us an explicit
    # writable path AND content. Run the regex on lowered (case-insensitive verbs)
    # but slice content from user_input to preserve original casing.
    if user_input:
        write_verb_re = re.compile(
            r'\b(?:create|write|save|append|add|store|put)\b[^\n]*?\bat\s+'
            r'(/[\w/._\-]+\.[A-Za-z0-9]+)\s+with\s+(?:the\s+)?(?:content|contents|text|body)\s*:?\s*',
            re.IGNORECASE | re.DOTALL,
        )
        m = write_verb_re.search(lowered)
        if m:
            path = m.group(1)
            content = user_input[m.end():].strip()
            if content:
                return SelectedTool(
                    tool_name="file",
                    params={"action": "write", "path": path, "content": content},
                    selection_reasoning="Deterministic match: explicit file write request",
                    selection_confidence=0.95,
                )

    # Shell command — "run: command" or "execute: command"
    shell_match = re.search(r'(?:run|execute):\s*(.+)', lowered)
    if shell_match:
        return SelectedTool(
            tool_name="shell",
            params={"action": "run", "command": shell_match.group(1).strip()},
            selection_reasoning="Deterministic match: explicit shell command",
            selection_confidence=0.95,
        )

    # World state — "what time is it", "system status", "what's your status"
    if any(p in lowered for p in ["what time", "system status", "world state",
                                   "your status", "gpu status"]):
        return SelectedTool(
            tool_name="introspect",
            params={"action": "world"},
            selection_reasoning="Deterministic match: system status query",
            selection_confidence=0.90,
        )

    return None


def needs_tool_routing(packet: CognitionPacket, user_input: str) -> bool:
    """
    Determine if the request likely needs MCP tool usage.

    This is a fast heuristic check before invoking the LLM for selection.
    Returns True if we should route to tool selection.
    """
    lowered = user_input.lower()

    # File operation indicators
    file_indicators = [
        "read ", "open ", "show ", "view ", "cat ",
        "write ", "save ", "create file",
        ".md", ".txt", ".json", ".py", ".yaml", ".yml",
        "/gaia", "/knowledge", "/app", "/docs"
    ]

    # Command execution indicators
    exec_indicators = [
        "run ", "execute ", "shell ", "command ",
        "ls ", "pwd", "git ", "docker "
    ]

    # Search/query indicators
    search_indicators = [
        "search ", "find ", "look for ", "where is ",
        "semantic search", "query "
    ]

    # Self-introspection / diagnostic indicators
    introspection_indicators = [
        "introspect", "your logs", "my logs", "diagnos",
        "check your", "check my", "service logs",
    ]

    for indicator in file_indicators + exec_indicators + search_indicators + introspection_indicators:
        if indicator in lowered:
            logger.debug(f"Tool routing triggered by indicator: '{indicator}'")
            return True

    # Check if available_mcp_tools in context suggests tool availability
    if packet.context.available_mcp_tools:
        logger.debug("Tool routing triggered by available_mcp_tools in context")
        return True

    return False


_HISTORY_TURNS = 4
_HISTORY_CHARS = 350


def _recent_conversation(packet: CognitionPacket) -> str:
    """The last few turns as plain text (GAIA_Project-6839): select_tool()
    used to see only the bare instruction — "please file that as an issue"
    carries no title/symptom/evidence of its own, so there was nothing to
    put in issue(file)'s params and she reached for file(write) instead,
    something generic enough to call with no context at all. The packet
    already carries this history (packet_builder.py), just not into this
    prompt."""
    try:
        snippets = getattr(getattr(packet, "context", None), "relevant_history_snippet", None) or []
    except Exception:
        return ""
    lines = []
    for snip in snippets[-_HISTORY_TURNS:]:
        role = getattr(snip, "role", "") or ""
        text = (getattr(snip, "summary", "") or "").strip()
        if role not in ("user", "assistant") or not text:
            continue
        lines.append(f"{role}: {text[:_HISTORY_CHARS]}")
    return "\n".join(lines)


def select_tool(
    packet: CognitionPacket,
    user_input: str,
    model,
    temperature: float = 0.15,
    decide: bool = False,
    examples: str = "",
    failed: str = "",
) -> Tuple[Optional[SelectedTool], List[SelectedTool]]:
    """
    Use low-temperature LLM generation to select the appropriate tool.

    Args:
        packet: The cognition packet with context
        user_input: The user's request
        model: LLM model to use for selection
        temperature: Generation temperature (default 0.15 for determinism)

    Returns:
        Tuple of (primary_selection, alternative_selections)
    """
    # ── Deterministic shortcut for explicit tool requests ──────────────
    # When the user names a specific tool or action, bypass LLM selection.
    # This prevents hallucinated tool calls when the selection model is weak.
    lowered = user_input.lower()
    # A second try after a failed call goes to the model: the shortcut would
    # pick the same call again.
    shortcut = None if failed else _deterministic_tool_match(lowered, user_input)
    if shortcut:
        logger.info("Tool selector: deterministic match → %s", shortcut.tool_name)
        _ledger(packet, path="deterministic", parsed=True, tool=shortcut.tool_name,
                param_keys=outcome_ledger.param_keys(shortcut.params),
                confidence=shortcut.selection_confidence)
        return shortcut, []

    # Build tool catalog for prompt
    tool_catalog = _build_tool_catalog()

    # 6839: without recent turns, a request like "please file that" or "note
    # this issue" gives the selector nothing to resolve "that"/"this" against
    # and no evidence to put in issue(file)'s params — omitted entirely when
    # there's no history, so plain tool requests ("read /foo") don't pay for it.
    # aidw.2: her own earlier questions that mean the same, with the call that
    # answered them (selector_examples.nearest, by embedding similarity).
    examples_block = f"\n{examples}" if examples else ""
    # gjuh.5: how the tools turned out before on this kind of request (counts
    # from the outcome ledger, mined in sleep). Off unless PATTERN_RECALL.
    from gaia_core.cognition import pattern_recall
    patterns_block, pattern_ids, recall_arm = pattern_recall.block_for(packet)
    if pattern_ids:
        logger.info("Tool selector: pattern recall %s", pattern_ids)
    # 2026-11-24: the first call failed on something a second choice can fix
    # (a wrong action, a missing parameter, a name that isn't there: the
    # error usually lists what is).
    failed_block = (
        f"\nYOUR FIRST CALL FAILED: {failed}\nChoose a call that will work: fix the action or the "
        "parameters from the error, or pick the tool that holds what was asked. Don't repeat the failed "
        "call. If no call can answer it, choose no tool.\n"
        if failed else ""
    )
    history_text = _recent_conversation(packet)
    history_block = (
        f"\nRECENT CONVERSATION (resolve \"it\"/\"that\"/\"this\" in the request against this):\n{history_text}\n"
        if history_text else ""
    )

    # aidw.1: no keyword asked for a tool; the question is whether answering
    # needs a lookup at all, and "none" is an ordinary answer.
    task = (
        "You decide whether GAIA needs to look something up before she answers this message. "
        "If her answer would state facts she has to read rather than remember (her own state, "
        "her memory palace, files, services, logs, the web, a campaign), choose the call that "
        "gives those facts. If the message is conversation, an opinion, creative writing, about "
        "the conversation itself, or already answered in the recent conversation, choose no tool."
        if decide else
        "You are a tool selector for GAIA. Given the user's request, select the most appropriate tool."
    )

    # Build selection prompt — schema uses string params (not object) to avoid
    # llama-cpp grammar hangs with unconstrained objects.
    prompt = f"""{task}

AVAILABLE TOOLS:
{tool_catalog}

IMPORTANT: Select a domain tool and specify the action. Examples:
  selected_tool="file", params='{{"action": "read", "path": "/foo"}}'
  selected_tool="issue", params='{{"action": "note", "id": "<id>", "text": "<what you found>"}}'
If you need to discover available actions, use introspect with action="tools".
{examples_block}{patterns_block}{history_block}{failed_block}
USER REQUEST: {user_input}

CONTEXT FROM PACKET:
- Session: {packet.header.session_id}
- Intent: {packet.intent.user_intent}
- Available tools: {packet.context.available_mcp_tools or 'all'}

Respond ONLY with valid JSON. Use exactly these four fields:
{{
    "selected_tool": "tool_name",
    "params": "{{\\"param1\\": \\"value1\\"}}",
    "reasoning": "Brief explanation of why this tool was selected",
    "confidence": 0.9
}}

If NO tool is appropriate, set selected_tool to empty string:
{{
    "selected_tool": "",
    "params": "{{}}",
    "reasoning": "Why no tool is needed",
    "confidence": 1.0
}}
"""

    # gjuh.5: which patterns this selection saw, and its A/B arm
    recall = ({"recall_arm": recall_arm, **({"patterns": pattern_ids} if pattern_ids else {})}
              if recall_arm else {})

    messages = [
        {"role": "system", "content": "You are a precise tool selector. Output only valid JSON with exactly four fields: selected_tool, params, reasoning, confidence."},
        {"role": "user", "content": prompt}
    ]

    try:
        extra_kwargs = _structured_json_kwargs(model, _TOOL_SELECT_SCHEMA)
        is_llama = type(model).__name__ == "Llama"
        if extra_kwargs:
            logger.debug("Tool selector: using structured JSON decoding (%s)", type(model).__name__)

        call_kwargs = dict(
            messages=messages,
            temperature=temperature,
            max_tokens=500,
            top_p=0.9,
            stream=False,
            **extra_kwargs,
        )

        # Use timeout wrapper for Llama to prevent grammar-constrained hangs
        try:
            if is_llama:
                result = _llama_with_timeout(model, _LLAMA_TIMEOUT_S, **call_kwargs)
            else:
                result = model.create_chat_completion(**call_kwargs)
        except TimeoutError:
            # Grammar-constrained generation hung — cannot safely retry on the
            # same model instance (llama-cpp is not thread-safe and the hung
            # thread may still be using it).  Bail out gracefully.
            logger.warning("Tool selection timed out; skipping tool routing for this turn")
            _ledger(packet, **recall, path="decide" if decide else "llm", parsed=False, error="timeout")
            return None, []

        # Extract response content
        content = _extract_content(result)
        logger.debug(f"Tool selector raw response: {content[:200]}...")

        # Try to extract JSON from the response (handle markdown code blocks)
        json_content = _extract_json_from_response(content)

        # Parse JSON response
        selection = json.loads(json_content)

        # Handle both null and empty string as "no tool"
        selected = selection.get("selected_tool")
        if selected is None or selected == "":
            logger.info(f"Tool selector determined no tool needed: {selection.get('reasoning')}")
            _ledger(packet, **recall, path="decide" if decide else "llm", parsed=True, tool="",
                    reasoning=outcome_ledger.clip(selection.get("reasoning")))
            return None, []

        # Parse params — may be a JSON string or an object (depending on
        # whether grammar constraints were active)
        raw_params = selection.get("params", {})
        logger.debug("Tool selector raw params (type=%s): %s", type(raw_params).__name__, str(raw_params)[:200])
        if isinstance(raw_params, str):
            raw_params = _parse_params(raw_params)
        if not isinstance(raw_params, dict):
            raw_params = {}

        # A pick that names no real tool/action never reaches MCP (it crashed
        # there: "Tool 'review' not found"). It's evidence for the ledger.
        invalid = _invalid_selection(selected, raw_params)
        if invalid:
            logger.warning("Tool selector picked an invalid tool: %s", invalid)
            _ledger(packet, **recall, path="decide" if decide else "llm", parsed=True, valid=False, tool=selected,
                    param_keys=outcome_ledger.param_keys(raw_params), error=invalid)
            return None, []

        # The model's own confidence is capped under the review-skip threshold
        # (agent_core skips review at >= 0.9, meant for deterministic matches):
        # a self-reported 0.9 sent an invalid pick straight to execution.
        try:
            llm_conf = min(float(selection.get("confidence", 0.5)), _LLM_CONFIDENCE_CAP)
        except (TypeError, ValueError):
            llm_conf = 0.5
        primary = SelectedTool(
            tool_name=selected,
            params=raw_params,
            selection_reasoning=selection.get("reasoning", ""),
            selection_confidence=llm_conf
        )

        # Parse alternatives if present (from unconstrained fallback responses)
        alternatives = []
        for alt in selection.get("alternatives", []):
            alt_params = alt.get("params", {})
            if isinstance(alt_params, str):
                try:
                    alt_params = json.loads(alt_params) if alt_params else {}
                except (json.JSONDecodeError, TypeError):
                    alt_params = {}
            alternatives.append(SelectedTool(
                tool_name=alt.get("tool", ""),
                params=alt_params if isinstance(alt_params, dict) else {},
                selection_reasoning=alt.get("reason", ""),
                selection_confidence=0.0
            ))

        logger.info(f"Tool selected: {primary.tool_name} (confidence={primary.selection_confidence}) "
                    f"params={json.dumps(primary.params, default=str)[:300]}")
        _ledger(packet, **recall, path="decide" if decide else "llm", parsed=True, valid=True, tool=primary.tool_name,
                param_keys=outcome_ledger.param_keys(raw_params),
                confidence=primary.selection_confidence,
                reasoning=outcome_ledger.clip(primary.selection_reasoning))
        return primary, alternatives

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse tool selection JSON: {e}")
        # The raw output is the evidence: what shape the model wrote.
        _ledger(packet, **recall, path="decide" if decide else "llm", parsed=False, error=str(e),
                raw=outcome_ledger.clip(content, outcome_ledger.RAW_CHARS))
        return None, []
    except Exception as e:
        logger.error(f"Tool selection failed: {e}")
        _ledger(packet, **recall, path="decide" if decide else "llm", parsed=False, error=outcome_ledger.clip(e))
        return None, []


def review_selection(
    packet: CognitionPacket,
    selected_tool: SelectedTool,
    model,
    temperature: float = 0.3
) -> Tuple[float, str]:
    """
    Have the Prime model review the tool selection for confidence.

    Args:
        packet: The cognition packet with context
        selected_tool: The tool that was selected
        model: LLM model to use for review
        temperature: Generation temperature

    Returns:
        Tuple of (confidence_score, reasoning)
    """
    review_prompt = f"""Review this tool selection for the given request.

USER REQUEST: {packet.content.original_prompt}

SELECTED TOOL: {selected_tool.tool_name}
PARAMETERS: {json.dumps(selected_tool.params)}
SELECTION REASONING: {selected_tool.selection_reasoning}

Evaluate:
1. Is this the right tool for the task?
2. Are the parameters correct and safe?
3. Could this cause unintended side effects?

Respond with JSON:
{{
    "approved": true/false,
    "confidence": 0.0 to 1.0,
    "reasoning": "Your assessment"
}}
"""

    messages = [
        {"role": "system", "content": "You are a careful reviewer ensuring tool selections are appropriate."},
        {"role": "user", "content": review_prompt}
    ]

    try:
        extra_kwargs = _structured_json_kwargs(model, _TOOL_REVIEW_SCHEMA)
        is_llama = type(model).__name__ == "Llama"
        if extra_kwargs:
            logger.debug("Tool review: using structured JSON decoding (%s)", type(model).__name__)

        call_kwargs = dict(
            messages=messages,
            temperature=temperature,
            max_tokens=200,
            stream=False,
            **extra_kwargs,
        )

        # Use timeout wrapper for Llama
        try:
            if is_llama:
                result = _llama_with_timeout(model, _LLAMA_TIMEOUT_S, **call_kwargs)
            else:
                result = model.create_chat_completion(**call_kwargs)
        except TimeoutError:
            # Cannot safely retry on the same model instance.
            # Auto-approve the selection rather than blocking the pipeline.
            logger.warning("Review timed out; auto-approving tool selection")
            # o9dh/saq3: was a 3-tuple (True, 0.5, "...") but this function
            # is typed/documented/called as (confidence, reasoning) -- the
            # sole caller does `confidence, reasoning = review_selection(...)`,
            # which would ValueError ("too many values to unpack") on every
            # timeout.
            return 0.5, "Review timed out — auto-approved"

        content = _extract_content(result)
        json_content = _extract_json_from_response(content)
        review = json.loads(json_content)

        confidence = review.get("confidence", 0.0)
        reasoning = review.get("reasoning", "")

        if not review.get("approved", False):
            confidence = min(confidence, 0.5)  # Cap confidence if not approved

        logger.info(f"Tool review: approved={review.get('approved')}, confidence={confidence} "
                    f"why={str(review.get('reasoning') or review.get('reason') or '')[:200]!r}")
        return confidence, reasoning

    except Exception as e:
        # Review model failed (often JSON parse errors from small models).
        # Fall back to the original selection confidence instead of returning 0.0,
        # which would block ALL tool usage when the review model can't produce JSON.
        fallback = selected_tool.selection_confidence
        logger.warning(f"Review failed ({e}); using selection confidence {fallback:.2f} as fallback")
        return fallback, f"Review failed: {e}; using selection confidence"


def _build_tool_catalog() -> str:
    """Build a formatted catalog of available tools for the selection prompt.

    Uses the consolidated domain tool format from domain_tools.py.
    Falls back to legacy allowlist format if domain_tools is unavailable.
    """
    try:
        from gaia_common.utils.domain_tools import build_prompt_catalog
        return build_prompt_catalog()
    except ImportError:
        # Fallback to legacy format
        lines = []
        for tool_name, info in AVAILABLE_TOOLS.items():
            if tool_name not in _PROMPT_TOOLS:
                continue
            lines.append(f"- {tool_name}: {info['description']}")
            if info['params']:
                lines.append(f"  Parameters: {', '.join(info['params'])}")
            if info.get("requires_approval"):
                lines.append("  Note: Requires user approval")
        return "\n".join(lines)


def _extract_content(result) -> str:
    """Extract content from various LLM response formats."""
    if isinstance(result, dict) and "choices" in result:
        choice = result["choices"][0]
        if isinstance(choice, dict):
            if "message" in choice:
                return choice["message"].get("content", "")
            return choice.get("text", "")
    return str(result)


def _extract_json_from_response(content: str) -> str:
    """
    Extract JSON from a response that might be wrapped in markdown code blocks.

    Handles:
    - ```json ... ```
    - ``` ... ```
    - Raw JSON
    """
    # Try to find JSON in code blocks first
    code_block_pattern = r'```(?:json)?\s*([\s\S]*?)```'
    matches = re.findall(code_block_pattern, content)
    if matches:
        return matches[0].strip()

    # Decode the first complete JSON object. A non-greedy regex stopped at the
    # first '}', which sits inside the nested params ("{\"action\": ...}"),
    # so every LLM selection failed to parse (gjuh.1). raw_decode respects
    # strings and nesting and ignores any trailing text.
    stripped = content.strip()
    start = stripped.find("{")
    if start >= 0:
        try:
            obj, end = json.JSONDecoder().raw_decode(stripped, start)
            return stripped[start:end]
        except json.JSONDecodeError:
            return stripped[start:]

    # Return as-is and let JSON parser handle it
    return stripped


def initialize_tool_routing(packet: CognitionPacket) -> CognitionPacket:
    """
    Initialize tool routing state on a packet if not present.

    Returns the packet with tool_routing initialized.
    """
    if packet.tool_routing is None:
        packet.tool_routing = ToolRoutingState()
    return packet


def inject_tool_result_into_packet(packet: CognitionPacket) -> CognitionPacket:
    """
    Inject tool execution result into the packet's context for final response.

    This adds the result as a DataField and to the sketchpad for easy reference.
    """
    if not packet.tool_routing or not packet.tool_routing.execution_result:
        return packet

    result = packet.tool_routing.execution_result
    tool = packet.tool_routing.selected_tool

    # prompt_builder.py's tool-result formatting (build_from_packet, ~line
    # 854) keys off flat names "web_search"/"web_fetch" — matching the older
    # MCP naming convention it was written against — not the domain/action
    # pair ("web" + action="search") the tool_routing pipeline actually uses.
    # Without this translation the flat-name check never matches, output
    # falls into the generic `elif output:` branch, and the model gets shown
    # a raw Python dict repr (str(output)) instead of the clean formatted
    # list — which produced garbled non-answers to genuine search results
    # (GAIA_Project-ssgd).
    _tool_name = tool.tool_name if tool else "unknown"
    _action = (tool.params or {}).get("action") if tool else None
    if _tool_name == "web" and _action == "search":
        _flat_tool_name = "web_search"
    elif _tool_name == "web" and _action == "fetch":
        _flat_tool_name = "web_fetch"
    else:
        _flat_tool_name = _tool_name

    # Create a data field with the tool result
    result_field = DataField(
        key="tool_result",
        value={
            "tool": _flat_tool_name,
            "params": tool.params if tool else {},
            "success": result.success,
            "output": result.output,
            "error": result.error
        },
        type="tool_execution_result",
        source="mcp_client"
    )

    packet.content.data_fields.append(result_field)

    # Also add to sketchpad for easy reference
    packet.reasoning.sketchpad.append(Sketchpad(
        slot="latest_tool_result",
        content=result.output if result.success else result.error,
        content_type="tool_output"
    ))

    return packet


# Failures a second choice can fix: the call was wrong (an action, a
# parameter, a name), not the service. Drawn from the outcome ledger
# (2026-11-24). Not retried: the service being down or erroring, approval
# waiting on a person, a site off the allowlist, a missing key.
_FIXABLE_ERROR_RE = re.compile(
    r"unknown action|not a valid, implemented tool|is required|are required|parameter required|"
    r"needs the parameter|needs text|must be one of|valid types|invalid \w+|not found|"
    r"is not a (?:file|directory)|path not allowed|which document|give \w+=",
    re.IGNORECASE)
_UNFIXABLE_ERROR_RE = re.compile(
    r"approval|allowlist|api_key|connectionpool|max retries|server error|timed? ?out|404 client error",
    re.IGNORECASE)


def fixable_tool_error(error: str) -> bool:
    """Whether a failed call's error says the call itself was wrong."""
    error = error or ""
    return bool(_FIXABLE_ERROR_RE.search(error)) and not _UNFIXABLE_ERROR_RE.search(error)
