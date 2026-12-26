"""
Tool Call Parser — detects and executes inline tool calls from model output.

Intercepts <tool_call>...</tool_call> tags in streaming model output,
executes the tool via MCP, and injects <tool_result>...</tool_result>
back into the generation context.

This replaces the 3-step heuristic pipeline (intent detection → LLM
selection → LLM review) with model-native tool calling.

Usage:
    parser = ToolCallParser(mcp_client)

    # During streaming generation:
    for token in model.generate(...):
        result = parser.feed(token)
        if result.type == "text":
            yield result.text          # Normal text, pass through
        elif result.type == "tool_executing":
            yield "[calling tool...]"   # Optional: show user
        elif result.type == "tool_result":
            # Inject result back into model context for continuation
            inject_into_context(result.tool_result_xml)
"""

import json
import os
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Dict, Any

logger = logging.getLogger("GAIA.ToolCallParser")

# Tags — the parser recognizes both <tool_call> and <tool_response> as call tags,
# since some model variants emit one or the other depending on training data.
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"
TOOL_RESULT_OPEN = "<tool_result>"
TOOL_RESULT_CLOSE = "</tool_result>"

# Meta-verb format — Unified Skill Architecture.
# Uses Gemma 4's NATIVE special tokens (single token IDs 46-51):
#   <|tool>verb(param=value, ...)<tool|>     — model emits a tool call
#   <|tool_response>...content...<tool_response|>  — injected result
# These are single tokens in the Gemma 4 vocabulary, not multi-token sequences.
META_TOOL_OPEN = "<|tool>"
META_TOOL_CLOSE = "<tool|>"
META_RESULT_OPEN = "<|tool_response>"
META_RESULT_CLOSE = "<tool_response|>"
# Also support the 4-token fallback for non-Gemma models
META_TOOL_OPEN_ALT = "<|tool|>"
META_TOOL_CLOSE_ALT = "<|/tool|>"

# GAIA_Project-415r: a 4th format observed live from Prime — the domain.action
# is embedded IN the opening tag itself (<tool_calling: knowledge.search>),
# with the body containing only bare params JSON (no "tool"/"action" keys).
# Structurally different from the three formats above (which have a
# fixed-string open tag and self-contained body), so it needs its own
# open-tag-header parsing phase — see _in_tool_calling_header in feed().
TOOL_CALLING_OPEN_PREFIX = "<tool_calling:"
TOOL_CALLING_CLOSE = "</tool_calling>"

# Regex for parsing verb(param=value, param=value) format
_META_VERB_RE = re.compile(
    r'^(\w+)\((.*)\)$', re.DOTALL
)
# Parse key=value or key="value with spaces"
_META_PARAM_RE = re.compile(
    r'(\w+)\s*=\s*(?:"([^"]*?)"|\'([^\']*?)\'|(\S+))'
)


def parse_meta_verb(raw: str) -> Optional[Dict[str, Any]]:
    """Parse a meta-verb call string into tool_name and params.

    Examples:
        'search(query="current time")' → {"tool": "search", "params": {"query": "current time"}}
        'do(skill="web-search", input="bitcoin")' → {"tool": "do", "params": {"skill": "web-search", ...}}
        'remember(fact="GAIA uses Gemma 4")' → {"tool": "remember", "params": {"fact": "..."}}

    Returns:
        Dict with "tool" and "params" keys, or None if parsing fails.
    """
    raw = raw.strip()
    m = _META_VERB_RE.match(raw)
    if not m:
        return None

    verb = m.group(1)
    args_str = m.group(2).strip()

    params = {}
    if args_str:
        for pm in _META_PARAM_RE.finditer(args_str):
            key = pm.group(1)
            # Groups 2, 3, 4 are the three capture alternatives (double-quoted, single-quoted, unquoted)
            value = pm.group(2) if pm.group(2) is not None else (
                pm.group(3) if pm.group(3) is not None else pm.group(4)
            )
            # Parse booleans and numbers
            if value is not None:
                if value.lower() == "true":
                    value = True
                elif value.lower() == "false":
                    value = False
                else:
                    try:
                        value = int(value)
                    except (ValueError, TypeError):
                        try:
                            value = float(value)
                        except (ValueError, TypeError):
                            pass
            params[key] = value

    return {"tool": verb, "params": params}


# j80s: a bare call written as text, "<remember(topic="Odile", detail="...")>"
# or "<search(query="whose ship")>". It reached the person as written: no
# parser knew the form, so it was neither run nor hidden.
_BARE_VERB_OPEN_RE = re.compile(r"<([a-z][a-z0-9_]{1,30})\(")
_BARE_VERB_CLOSE = ")>"
# 0wmy: the tag form, "<knowledge>recall(topic="Maddox Quarrel")</knowledge>":
# the tool in the tag, the action as the call.
_TAG_VERB_OPEN_RE = re.compile(r"<([a-z][a-z0-9_]{1,30})>([a-z][a-z0-9_]{1,30})\(")
_BARE_VERB_PARTIAL_RE = re.compile(r"<[a-z0-9_]{0,31}(?:>[a-z0-9_]{0,31})?$")   # an opener still arriving

_FENCE_RE = re.compile(r"^\s*(```|~~~)", re.MULTILINE)
_OPEN_QUOTES = ("\u201c", "\u00ab", "\u300c", "\u2018")
_CLOSE_QUOTES = {"\u201c": "\u201d", "\u00ab": "\u00bb", "\u300c": "\u300d", "\u2018": "\u2019"}


def quoted_context(before: str) -> str:
    """Where text that follows `before` sits, if it is quoted: "code block",
    "blockquote", "inline code" or "quotation"; "" where a call can be."""
    if len(_FENCE_RE.findall(before or "")) % 2:
        return "code block"
    line = (before or "").rsplit("\n", 1)[-1]
    if line.lstrip().startswith(">"):
        return "blockquote"
    if line.replace("```", "").count("`") % 2:
        return "inline code"
    if line.count('"') % 2:
        return "quotation"
    for o in _OPEN_QUOTES:
        if line.count(o) > line.count(_CLOSE_QUOTES[o]):
            return "quotation"
    return ""


class ParseEventType(Enum):
    TEXT = "text"
    TOOL_CALL_DETECTED = "tool_call_detected"
    TOOL_EXECUTING = "tool_executing"
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"


@dataclass
class ParseEvent:
    """Event emitted by the parser during streaming."""
    type: ParseEventType
    text: str = ""
    tool_name: str = ""
    tool_action: str = ""
    tool_params: Dict[str, Any] = None
    tool_result: Any = None
    tool_result_xml: str = ""
    error: str = ""


class ToolCallParser:
    """
    Streaming parser for inline tool calls in model output.

    Accumulates tokens, detects <tool_call>...</tool_call> boundaries,
    parses the JSON payload, and signals the caller to execute + reinject.
    """

    def __init__(self):
        self._buffer = ""
        self._in_tool_call = False
        self._is_meta_verb = False
        self._in_tool_calling_header = False
        self._pending_tool_calling_header = None
        self._bare_verb = ""
        self._bare_tool = ""
        self._tool_calls_found: List[Dict] = []
        self._emitted = ""   # the plain text let through so far, to tell a quote from a call

    def reset(self):
        """Reset parser state for a new generation."""
        self._buffer = ""
        self._in_tool_call = False
        self._is_meta_verb = False
        self._in_tool_calling_header = False
        self._pending_tool_calling_header = None
        self._bare_verb = ""
        self._bare_tool = ""
        self._tool_calls_found = []
        self._emitted = ""

    def feed(self, token: str) -> List[ParseEvent]:
        """
        Feed a token to the parser.

        Returns a list of ParseEvents:
        - TEXT events for normal content
        - TOOL_CALL_DETECTED when a complete tool call is found
        """
        events = []
        self._buffer += token

        while True:
            if self._in_tool_calling_header:
                # GAIA_Project-415r: mid-header for <tool_calling: domain.action>
                # — the domain.action lives INSIDE the open tag, so we can't
                # transition to _in_tool_call until we've seen the '>' that
                # closes the header itself.
                close_idx = self._buffer.find(">")
                if close_idx == -1:
                    break  # header not fully received yet — wait for more tokens
                self._pending_tool_calling_header = self._buffer[:close_idx].strip()
                self._buffer = self._buffer[close_idx + 1:]
                self._in_tool_calling_header = False
                self._in_tool_call = True
                self._active_close_tag = TOOL_CALLING_CLOSE
                continue

            if not self._in_tool_call:
                # Look for tool call opening tags — check all supported formats.
                # Priority: Gemma 4 native tokens first, then XML-style tags.
                _candidates = [
                    (self._buffer.find(META_TOOL_OPEN), META_TOOL_OPEN, META_TOOL_CLOSE, True, False),
                    (self._buffer.find(TOOL_CALL_OPEN), TOOL_CALL_OPEN, TOOL_CALL_CLOSE, False, False),
                    (self._buffer.find(TOOL_RESPONSE_OPEN), TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE, False, False),
                    (self._buffer.find(TOOL_CALLING_OPEN_PREFIX), TOOL_CALLING_OPEN_PREFIX, None, False, True),
                ]
                _bare = _BARE_VERB_OPEN_RE.search(self._buffer)
                if _bare:
                    _candidates.append((_bare.start(), _bare.group(0), _BARE_VERB_CLOSE, False, False))
                _tag = _TAG_VERB_OPEN_RE.search(self._buffer)
                if _tag:
                    _candidates.append((_tag.start(), _tag.group(0), ")</" + _tag.group(1) + ">", False, False))
                # Pick the earliest match
                best = None
                for idx, otag, ctag, is_meta, is_tool_calling in _candidates:
                    if idx != -1 and (best is None or idx < best[0]):
                        best = (idx, otag, ctag, is_meta, is_tool_calling)

                if best is None:
                    open_idx = -1
                else:
                    open_idx, open_tag, close_tag, self._is_meta_verb, is_tool_calling = best

                if open_idx == -1:
                    # No tag found — emit all buffered text except last few chars
                    # (which might be a partial tag like "<tool_" or "<|tool")
                    _longest_tag = max(len(META_TOOL_OPEN), len(TOOL_RESPONSE_OPEN), len(TOOL_CALLING_OPEN_PREFIX))
                    safe_len = len(self._buffer) - _longest_tag
                    _partial = _BARE_VERB_PARTIAL_RE.search(self._buffer[-40:])
                    if _partial:
                        safe_len = min(safe_len, len(self._buffer) - (len(self._buffer[-40:]) - _partial.start()))
                    if safe_len > 0:
                        events.append(self._text(self._buffer[:safe_len]))
                        self._buffer = self._buffer[safe_len:]
                    break
                else:
                    # Emit text before the tag
                    if open_idx > 0:
                        events.append(self._text(self._buffer[:open_idx]))
                    if self._quoted(open_tag):
                        # Quoted markup (a reply repeating what someone wrote)
                        # is shown as written, never run.
                        events.append(self._text(open_tag))
                        self._buffer = self._buffer[open_idx + len(open_tag):]
                        continue
                    self._buffer = self._buffer[open_idx + len(open_tag):]
                    if is_tool_calling:
                        self._in_tool_calling_header = True
                        continue
                    _tm = _TAG_VERB_OPEN_RE.fullmatch(open_tag)
                    if _tm:
                        self._bare_tool, self._bare_verb = _tm.group(1), _tm.group(2)
                    else:
                        self._bare_tool = ""
                        self._bare_verb = open_tag[1:-1] if close_tag == _BARE_VERB_CLOSE else ""
                    self._in_tool_call = True
                    self._active_close_tag = close_tag

            if self._in_tool_call:
                # Look for closing tag
                close_tag = getattr(self, '_active_close_tag', TOOL_CALL_CLOSE)
                close_idx = self._buffer.find(close_tag)
                if close_idx == -1:
                    # Haven't received the full tool call yet — wait for more tokens
                    break
                else:
                    # Extract the tool call content
                    tool_content = self._buffer[:close_idx].strip()
                    self._buffer = self._buffer[close_idx + len(close_tag):]
                    self._in_tool_call = False

                    # Parse based on format
                    if self._pending_tool_calling_header is not None:
                        # <tool_calling: domain.action>{params}</tool_calling>
                        event = self._parse_tool_calling_variant(
                            tool_content, self._pending_tool_calling_header
                        )
                        self._pending_tool_calling_header = None
                    elif self._bare_verb:
                        parsed = parse_meta_verb(f"{self._bare_verb}({tool_content})")
                        if parsed and self._bare_tool:
                            event = ParseEvent(type=ParseEventType.TOOL_CALL_DETECTED, tool_name=self._bare_tool,
                                               tool_action=self._bare_verb, tool_params=parsed["params"])
                        elif parsed:
                            event = ParseEvent(type=ParseEventType.TOOL_CALL_DETECTED, tool_name=parsed["tool"],
                                               tool_params=parsed["params"])
                        else:
                            opened = (f"<{self._bare_tool}>{self._bare_verb}(" if self._bare_tool
                                      else f"<{self._bare_verb}(")
                            event = ParseEvent(type=ParseEventType.TOOL_ERROR,
                                               error=f"Failed to parse call: {tool_content[:80]}",
                                               text=opened + tool_content + close_tag)
                        logger.info("Tool call detected: %s(action=%s, %s)", event.tool_name,
                                    event.tool_action, event.tool_params)
                        self._bare_verb = self._bare_tool = ""
                    elif getattr(self, '_is_meta_verb', False):
                        # Meta-verb format: verb(param=value, ...)
                        parsed = parse_meta_verb(tool_content)
                        if parsed:
                            event = ParseEvent(
                                type=ParseEventType.TOOL_CALL_DETECTED,
                                tool_name=parsed["tool"],
                                tool_params=parsed["params"],
                            )
                        else:
                            event = ParseEvent(
                                type=ParseEventType.TOOL_ERROR,
                                error=f"Failed to parse meta-verb: {tool_content[:80]}",
                                text=META_TOOL_OPEN + tool_content + META_TOOL_CLOSE,
                            )
                    else:
                        # JSON format: {"tool": "...", "action": "...", ...}
                        event = self._parse_tool_call(tool_content)

                    events.append(event)
                    self._tool_calls_found.append({
                        "tool": event.tool_name,
                        "action": event.tool_action,
                        "params": event.tool_params,
                    })

        return events

    def _text(self, text: str) -> ParseEvent:
        self._emitted = (self._emitted + text)[-20000:]
        return ParseEvent(type=ParseEventType.TEXT, text=text)

    def _quoted(self, open_tag: str) -> bool:
        """Whether a tag starting here sits inside quoted text rather than where
        the model makes a call: a blockquote line, an open quotation mark or
        inline code span on its line, or (QUOTED_TOOL_CALL_MODE=enforce) a
        fenced code block."""
        where = quoted_context(self._emitted)
        if not where:
            return False
        if where == "code block":
            from gaia_common.utils.flag_defaults import quoted_tool_call_mode
            if quoted_tool_call_mode() != "enforce":
                logger.warning("harden-log: tool call %s inside a code block would be shown as text under "
                               "QUOTED_TOOL_CALL_MODE=enforce; running it", open_tag)
                return False
        logger.info("Tool-call markup inside %s shown as text, not run", where)
        return True

    def drain(self) -> str:
        """The plain text held back in case it opens a tool call, handed over
        now (a flush in the stream: that message is complete). Nothing while
        a call is open: that stays for the parser to finish."""
        if self._in_tool_call or self._in_tool_calling_header:
            return ""
        text, self._buffer = self._buffer, ""
        self._emitted = (self._emitted + text)[-20000:]
        return text

    def flush(self) -> List[ParseEvent]:
        """Flush any remaining buffered text."""
        events = []
        if self._buffer or self._in_tool_calling_header:
            if self._in_tool_calling_header:
                # Generation ended mid-header (never saw the '>' that closes
                # <tool_calling: domain.action>) — malformed, emit as text
                # rather than silently dropping it.
                logger.warning("Unclosed <tool_calling: ...> header — emitting as text")
                events.append(ParseEvent(type=ParseEventType.TEXT, text=TOOL_CALLING_OPEN_PREFIX + self._buffer))
            elif self._in_tool_call:
                # Unclosed tool call — emit as text (malformed)
                open_tag = (TOOL_CALLING_OPEN_PREFIX if self._pending_tool_calling_header is not None
                            else f"<{self._bare_tool}>{self._bare_verb}(" if self._bare_tool
                            else f"<{self._bare_verb}(" if self._bare_verb else TOOL_CALL_OPEN)
                logger.warning("Unclosed tool-call tag — emitting as text")
                events.append(ParseEvent(type=ParseEventType.TEXT, text=open_tag + self._buffer))
            else:
                events.append(ParseEvent(type=ParseEventType.TEXT, text=self._buffer))
            self._buffer = ""
            self._in_tool_call = False
            self._in_tool_calling_header = False
            self._pending_tool_calling_header = None
            self._bare_verb = self._bare_tool = ""
        return events

    def _parse_tool_call(self, json_str: str) -> ParseEvent:
        """Parse a tool call JSON string into a ParseEvent.

        Includes repair logic for common model malformations:
        - ``"tool":"name":"web_search"`` → ``"tool_name":"web_search"``
        - ``"action":"query":`` → ``"action":"query",``
        """
        import re as _re
        raw = json_str.strip()

        # Repair: "tool":"name":"actual" → "tool_name":"actual"
        # Small models often emit this double-colon pattern
        repaired = _re.sub(
            r'"tool"\s*:\s*"name"\s*:\s*"',
            '"tool_name":"',
            raw,
        )
        # Repair: "action":"verb": "value" → "action":"verb", "value_key": "value"
        repaired = _re.sub(
            r'"action"\s*:\s*"(\w+)"\s*:\s*"',
            r'"action":"\1", "query":"',
            repaired,
        )

        for attempt in (repaired, raw):
            try:
                data = json.loads(attempt)
                # Normalize: accept both "tool" and "tool_name" keys
                tool = data.get("tool") or data.get("tool_name") or data.get("name") or ""
                action = data.get("action", "")
                # Remove tool and action from params, keep the rest
                params = {k: v for k, v in data.items() if k not in ("tool", "tool_name", "name", "action")}

                if attempt != raw:
                    logger.info("Tool call JSON repaired: %s → %s", raw[:80], attempt[:80])

                logger.info("Tool call detected: %s(action=%s, %s)", tool, action, params)

                return ParseEvent(
                    type=ParseEventType.TOOL_CALL_DETECTED,
                    tool_name=tool,
                    tool_action=action,
                    tool_params=params,
                )
            except json.JSONDecodeError:
                continue

        logger.warning("Malformed tool call JSON (repair failed): %s", raw[:100])
        return ParseEvent(
            type=ParseEventType.TOOL_ERROR,
            error=f"Malformed tool call JSON",
            text=f"{TOOL_CALL_OPEN}{json_str}{TOOL_CALL_CLOSE}",
        )

    def _parse_tool_calling_variant(self, params_str: str, header: str) -> ParseEvent:
        """Parse <tool_calling: domain.action>{params}</tool_calling> (GAIA_Project-415r).

        `header` is "domain.action" (or just "domain" with no action) captured
        from inside the opening tag; `params_str` is a bare params JSON object
        with no "tool"/"action" keys of its own.
        """
        header = (header or "").strip()
        if "." in header:
            tool, action = header.split(".", 1)
        else:
            tool, action = header, ""

        params: Dict[str, Any] = {}
        raw = (params_str or "").strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    params = parsed
            except json.JSONDecodeError:
                logger.warning(
                    "Malformed <tool_calling: %s> params JSON (repair failed): %s",
                    header, raw[:100],
                )
                return ParseEvent(
                    type=ParseEventType.TOOL_ERROR,
                    error="Malformed tool_calling params JSON",
                    text=f"{TOOL_CALLING_OPEN_PREFIX} {header}>{params_str}{TOOL_CALLING_CLOSE}",
                )

        if not tool:
            return ParseEvent(
                type=ParseEventType.TOOL_ERROR,
                error=f"Empty tool name in <tool_calling: {header}>",
                text=f"{TOOL_CALLING_OPEN_PREFIX} {header}>{params_str}{TOOL_CALLING_CLOSE}",
            )

        logger.info("Tool call detected (tool_calling variant): %s(action=%s, %s)", tool, action, params)
        return ParseEvent(
            type=ParseEventType.TOOL_CALL_DETECTED,
            tool_name=tool,
            tool_action=action,
            tool_params=params,
        )

    @property
    def tool_calls(self) -> List[Dict]:
        """Return all tool calls detected so far."""
        return self._tool_calls_found


def format_tool_result(result: Any) -> str:
    """Format a tool execution result as XML for context injection. Content a
    tool returned is defused and its AI-addressed lines pointed out (wuns)."""
    if isinstance(result, dict):
        result_str = json.dumps(result, default=str, ensure_ascii=False)
    elif isinstance(result, str):
        result_str = result
    else:
        result_str = str(result)

    # Truncate very long results to avoid context overflow
    if len(result_str) > 4000:
        result_str = result_str[:4000] + "\n... (truncated)"

    from gaia_common.utils.untrusted import mark_untrusted
    return f"{TOOL_RESULT_OPEN}{mark_untrusted(result_str)}{TOOL_RESULT_CLOSE}"


# Knowledge search scores (cosine): what's about the question scores ~0.35
# and up; unrelated passages ~0.2 and below (measured 2026-12-11).
WEAK_MATCH = 0.3
WEAK_MATCH_NOTE = ("(Nothing found matches this closely: these are only the nearest passages, and they "
                   "may not be about it at all.)")


def _result_line(row: dict) -> str:
    """One row of a list-shaped result as a readable line with its source."""
    body = (row.get("fact") or row.get("snippet") or row.get("content")
            or row.get("text") or row.get("summary") or "")
    title = (row.get("source") or row.get("title") or row.get("name")
             or os.path.basename(str(row.get("filename") or "")) or "")
    url = row.get("url") or row.get("link") or row.get("href") or ""
    when = row.get("looked_up") or ""
    # w8c9: what kind of site it is, so an AI-written page isn't taken for research.
    from gaia_common.utils.source_kinds import site_kind
    kind = site_kind(url) if url.startswith(("http://", "https://")) else None
    where = ", ".join(x for x in (title, kind, f"looked up {when}" if when else "", url) if x)
    flags = [f for f in ("stale", "disputed") if row.get(f)]
    line = f"- {' '.join(str(body).split())}" if body else f"- {title}"
    if where and (body or url):
        line += f" ({where})"
    if flags:
        line += f" [{', '.join(flags)}]"
    return line


# The turn that answers from a tool's result. The full system prompt is not
# carried: with GAIA's ~8k-char prompt and the result inside it, Core re-called
# the tool 4/4 on a live A/B (2026-10-29); this shape answered 5/6 (gjuh.7).
TOOL_ANSWER_SYSTEM = (
    "You are GAIA. You already used a tool for this "
    "request; what it returned is in the user's "
    "message. Answer the request from it, in plain "
    "text.\n"
    "- If it returned what was asked for: answer "
    "from it, and name where it came from.\n"
    "- Say only what the tool did. If it did something "
    "other than what they asked (saving a note to your "
    "memory sends nothing to anyone), say what you did "
    "and that you can't do what they asked.\n"
    "- If it failed: say so in one short sentence and "
    "pivot back to the conversation. Do NOT invent "
    "error-report URLs, web forms, support emails, "
    "ticket-filing instructions, or technical-team "
    "contact info — none of those exist. The error is "
    "logged internally already.\n"
    # 2026-12-05, A/B on the live engine, a search that didn't hold the
    # answer: without this, 4/5 replies gave a number "according to
    # Wikipedia" the page didn't have, 1/5 "let me try another query"; with
    # it, 4/5 said the search didn't have it and gave hers as her own.
    # Results that held the answer: 5/5 either way.
    "- If it returned something, but not what was asked: say it didn't have "
    "the answer. If you know the answer yourself, give it in this same reply "
    "and say it's from your own knowledge. This reply is your whole answer: "
    "don't say you'll look, check or come back."
)


_REFERS_BACK_RE = re.compile(r"\b(?:it|its|that|this|those|these|them|they|the same)\b", re.I)


_ASKS_TO_KEEP_RE = re.compile(
    r"\b(?:remember|save|store|keep|note|write\s+(?:it|that|this)\s+down|jot|record|log)\b", re.I)


def asked_to_keep(user_input: str) -> bool:
    """Whether the request asks her to save, store or remember something."""
    return bool(_ASKS_TO_KEEP_RE.search(user_input or ""))


def tool_answer_messages(user_input: str, tool_label: str, tool_text: str,
                         earlier: str = "", failed: bool = False, own_note: str = "") -> list:
    """System + user messages for answering a request a tool already served.

    Result first, then the request as something already done: with the
    question first and ~4k chars after it, Core carried on writing the page;
    with the bare request last, an imperative one made her call the tool again
    (A/B on the live engine, 2026-10-28). "You already did that" claimed the
    request done whatever the tool was: asked to post in a Discord channel she
    stored a palace note and said "It's in the Grotto now", 5/5 (2026-11-12);
    it names the call instead. No '---' rule between result and
    request: Core read it as a section break and carried on past it, echoing
    it in 10/20 replies vs 0/20 without, same answers (gjuh.8, 2026-10-29).

    `earlier`, their message before this one, is shown when the request
    points back at it: "research on it" alone left her no way to see that a
    search for the outages had returned Microsoft's home pages, and she
    reported those as her findings (2026-11-19).

    `failed`: the call didn't work. It is said so, plainly, in place of "it
    returned the following": introspect(trace) failed, and framed as a result
    she answered "I checked the recent history" (av4l)."""
    before = ""
    if own_note and not failed:
        # jdxm: asked "And his castle?", she saved a note on her own and the
        # reply described the saved record (its id, its size) instead of
        # answering. A note she keeps is hers; the reply answers them.
        return [
            {"role": "system", "content": TOOL_ANSWER_SYSTEM},
            {"role": "user", "content": (
                f"You saved a note for yourself with {tool_label}: \"{own_note[:600]}\" "
                f"They didn't ask for it; keeping it was your own choice.\n\n"
                f'They asked: "{user_input}" Answer what they asked. '
                f"Your reply to them:")},
        ]
    if earlier and earlier.strip() != user_input.strip() and _REFERS_BACK_RE.search(user_input or ""):
        before = f'Just before, they had said: "{earlier.strip()[:600]}"\n'
    if failed:
        return [
            {"role": "system", "content": TOOL_ANSWER_SYSTEM},
            {"role": "user", "content": (
                f"{tool_label} FAILED. It did not run, so nothing was checked, read or changed. "
                f"The error:\n\n{tool_text}\n\n"
                f'{before}They asked: "{user_input}" What you did: you tried to call {tool_label}, '
                f"and it failed. Don't say you checked, looked or found anything. Your reply to them:")},
        ]
    return [
        {"role": "system", "content": TOOL_ANSWER_SYSTEM},
        {"role": "user", "content": (
            f"{tool_label} returned the following.\n\n{tool_text}\n\n"
            f'{before}They asked: "{user_input}" What you did: you called {tool_label}, '
            f"and it returned the above. Your reply to them:")},
    ]


def document_answer_messages(user_input: str, title: str, text: str) -> list:
    """System + user messages for answering from one of her own documents, marked
    off so she doesn't carry on writing it. On "How does your mind work?" the tool
    shape failed 3/3 (she fell back on her weights' account of herself); this one
    kept to the text 9/9 across three questions on Prime (2026-11-04)."""
    return [
        {"role": "system", "content": TOOL_ANSWER_SYSTEM},
        {"role": "user", "content": (
            f"You just read {title}.\n\n<document>\n{text}\n</document>\n\n"
            f'Someone asks you: "{user_input}"\n\nAnswer them in your own words, as yourself.')},
    ]


def is_tool_answer(messages: list) -> bool:
    """Whether `messages` are the tool-answer shape: the reply is written from
    a result already in hand. Core answers those bare — the deliberation
    adapter recited the result's opening instead (file read 6/6 recited vs
    0/6 bare, 2026-10-29), as it did over search results and recalled
    exchanges (8xr4.20, 6qzb)."""
    return bool(messages) and messages[0].get("role") == "system" \
        and messages[0].get("content") == TOOL_ANSWER_SYSTEM


FRONT_PAGES_NOTE = ("Nothing on the subject came back: these are sites' front pages "
                    "(home, sign-in, support), not pages about what was searched.")


def _is_front_page(url: str) -> bool:
    from urllib.parse import urlparse
    if not url:
        return False
    parts = urlparse(url if "://" in url else f"https://{url}")
    path = parts.path.lower()
    # An aggregator's topic page (news.google.com/topics/CAAq...) lists stories too.
    if re.match(r"^/(?:topics?|sections?|hub)/", path):
        return True
    if "=" in parts.query:  # "?v=..." is a video, "?id=..." an article; "?_" is nothing
        return False
    segments = [seg for seg in path.split("/") if seg]
    return len(segments) <= 1 and all(
        re.fullmatch(r"[a-z]+(?:-[a-z]+){0,2}(?:\.html?)?", seg) for seg in segments)


def front_pages_only(rows: Any) -> bool:
    """Whether search results are sites' front pages ("nbcnews.com/",
    "cbsnews.com/world/", "aol.com/?_"), two in three or more: a search for
    "recent news headlines" returned five, and she made up three stories from
    them (bxzc, 2026-11-06). A story's address has an id, a date or a long
    slug; a front page's has at most one short section ("world", "richland-wa")."""
    rows = [r for r in rows or [] if isinstance(r, dict)]
    if len(rows) < 2:
        return False
    fronts = sum(_is_front_page(str(r.get("url") or r.get("href") or r.get("link") or "")) for r in rows)
    return fronts * 3 >= len(rows) * 2


def _tool_result_text(result: Any, limit: int = 4000, question: str = "") -> str:
    """A tool result as plain text for the model to answer from (ecnc).

    format_tool_result's XML-wrapped JSON reads as more protocol to imitate,
    and buries a fetched page or a list of facts under keys and escapes. Here:
    a page is its title/url then its text; a list of results is one line each
    with its source; palace recall shows the lookups (facts with sources),
    not the AAAK codes; a failure is the error and its hint; anything else is
    compact JSON.
    """
    if result is None:
        return "(no result)"
    if isinstance(result, str):
        text = result
    elif isinstance(result, list):
        text = "\n".join(_result_line(r) if isinstance(r, dict) else f"- {r}" for r in result) or "(no results)"
        # A search's nearest passages aren't necessarily about it: asked
        # what save scumming is, she got five of her own design documents
        # (best match 0.22) and answered "from my own experience" (jnea).
        scores = [r.get("score") for r in result if isinstance(r, dict)]
        if scores and all(isinstance(x, (int, float)) for x in scores) and max(scores) < WEAK_MATCH:
            text = f"{WEAK_MATCH_NOTE}\n{text}"
    elif isinstance(result, dict):
        if result.get("ok") is False and (result.get("error") or result.get("hint")):
            text = f"Failed: {result.get('error', 'unknown error')}"
            if result.get("hint"):
                text += f"\n{result['hint']}"
        elif isinstance(result.get("content") or result.get("text"), str):
            from gaia_common.utils.source_kinds import site_kind
            _url = str(result.get("url") or "")
            _kind = site_kind(_url) if _url.startswith(("http://", "https://")) else None
            head = [x for x in (result.get("title"), _url, f"({_kind})" if _kind else "") if x]
            # The part asked for, and it says so: cut off without a word, both
            # minds invented what came after (g47g).
            from gaia_common.utils.doc_sections import excerpt_for
            text = "\n".join(head + [excerpt_for(result.get("content") or result.get("text"), question, limit)])
            return text.strip() or "(empty result)"
        else:
            rows = result.get("lookups") or result.get("results")
            # sk6m: palace(status) answers "works": 13, a count, not a list.
            _works = result.get("works")
            works = [w for w in _works if isinstance(w, dict) and w.get("text")] \
                if isinstance(_works, list) else []
            if works:
                # A work she knows outranks scraps about it: with lookups
                # alone she made up how The Raven ends (8ail, 2026-11-03).
                text = "\n\n".join(f"{w.get('name', 'Text')}, from memory:\n{w['text']}" for w in works)
                if isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows):
                    text += "\n\nAlso noted:\n" + "\n".join(_result_line(r) for r in rows)
            elif isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows):
                text = "\n".join(_result_line(r) for r in rows)
                if result.get("note"):
                    text = f"{result['note']}\n{text}"
                if front_pages_only(rows):
                    text = f"{FRONT_PAGES_NOTE}\n{text}"
            elif isinstance(rows, list) and not rows:
                text = result.get("note") or "(no results)"
            else:
                text = json.dumps({k: v for k, v in result.items() if k != "ok"},
                                  default=str, ensure_ascii=False)
    else:
        text = str(result)
    text = text.strip() or "(empty result)"
    if len(text) > limit:
        text = f"{text[:limit]}\n... (cut off here: {limit} of {len(text)} characters shown)"
    return text


def build_tool_schema_injection() -> str:
    """
    Build the tool schema string to inject in the system prompt.

    This is the SAME format used in Primary School training data,
    so the model recognizes the syntax at inference time.
    """
    try:
        from gaia_common.utils.domain_tools import DOMAIN_TOOLS, DOMAIN_ACTIONS, SENSITIVE_ACTIONS
    except ImportError:
        return ""

    lines = ["You have these tools available:"]
    for domain, spec in DOMAIN_TOOLS.items():
        if spec.get("dynamic"):
            lines.append(f"- fabric(pattern, input): {spec['description']}")
            continue
        actions = DOMAIN_ACTIONS.get(domain, [])
        action_str = "|".join(actions[:8])
        if len(actions) > 8:
            action_str += f"|... ({len(actions)} total)"
        lines.append(f"- {domain}(action): {action_str}")

    lines.append("")
    lines.append(f"Call tools inline: {TOOL_CALL_OPEN}{{\"tool\":\"domain\",\"action\":\"verb\",...}}{TOOL_CALL_CLOSE}")
    lines.append(f"Results appear as: {TOOL_RESULT_OPEN}...{TOOL_RESULT_CLOSE}")
    return "\n".join(lines)


_URL_RE = re.compile(r"https?://[^\s<>()\"']+", re.I)


def fill_missing_url(tool: str, action: str, params: Optional[Dict[str, Any]], message: str) -> Dict[str, Any]:
    """web(fetch) with no url, when the person's message names exactly one: use
    it. Prime drops the url from a call it otherwise gets right, and the person
    already said which page. With several, or none, it is hers to choose."""
    params = dict(params or {})
    if (tool or "").lower() != "web" or (action or "").lower() != "fetch" or str(params.get("url") or "").strip():
        return params
    urls = {u.rstrip(".,;:!?") for u in _URL_RE.findall(message or "")}
    if len(urls) == 1:
        params["url"] = urls.pop()
        logger.info("web(fetch) had no url; using the one in the message: %s", params["url"])
    return params


def tool_result_text(result: Any, limit: int = 4000, question: str = "") -> str:
    """_tool_result_text, made safe to put in front of her (wuns): what a tool
    returned is content she read, not someone talking to her."""
    from gaia_common.utils.untrusted import mark_untrusted, readable_share
    src = ""
    if isinstance(result, dict):
        src = str(result.get("url") or result.get("path") or result.get("title") or "")[:120]
    text = _tool_result_text(result, limit, question)
    safe = mark_untrusted(text, src)
    # Cut first, then filtered: what was left out wasn't made up for, and a
    # search came back as nothing but the note (jnea, 2026-12-11). When the
    # filter took a good share of a result that was cut, read further and
    # cut what's left.
    if len(text) >= limit * 0.9 and readable_share(text, safe) < 0.75:
        more = mark_untrusted(_tool_result_text(result, limit * 4, question), src)
        if readable_share(text, more) > readable_share(text, safe):
            safe = more if len(more) <= limit else (
                f"{more[:limit]}\n... (cut off here: {limit} characters shown, after the passages "
                f"addressed to AI assistants were left out)")
    return safe
