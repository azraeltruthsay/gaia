"""
GAIA MCP Tools - Tool Dispatcher and Implementations.
"""

import asyncio
import contextvars
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List

from gaia_common.utils import get_logger
try:
    from gaia_common.utils.error_logging import log_gaia_error
except ImportError:
    def log_gaia_error(lgr, code, detail="", **kw):
        lgr.error("[%s] %s", code, detail)
from gaia_common.config import Config
from gaia_common.utils.safe_execution import run_shell_safe
from gaia_common.utils.gaia_rescue_helper import GAIARescueHelper
from gaia_common.utils.vector_indexer import VectorIndexer
from gaia_common.utils.cfr_manager import CFRManager
from gaia_common.utils.world_state import world_state_detail
from gaia_common.utils.service_client import get_study_client

from .approval import ApprovalStore
from .web_tools import web_search, web_fetch, web_trust_domain, trust_domain_problem
from .browser_tools import browser_tool as _browser_tool
from .kanka_tools import (
    kanka_list_campaigns, kanka_search, kanka_list_entities,
    kanka_get_entity, kanka_create_entity, kanka_update_entity, kanka_name_hashes,
)
from .notebooklm_tools import (
    notebooklm_list_notebooks, notebooklm_get_notebook,
    notebooklm_list_sources, notebooklm_list_notes,
    notebooklm_list_artifacts, notebooklm_chat,
    notebooklm_download_audio, notebooklm_generate_audio,
    notebooklm_create_note,
    notebooklm_add_text_source,
)
from .discord_tools import discord_post
from .listener_tools import (
    audio_listen_start, audio_listen_stop, audio_listen_status,
)
from .inbox_tools import (
    audio_inbox_status, audio_inbox_list, audio_inbox_review,
    audio_inbox_process,
)
from .fabric_tools import fabric_schemas, execute_fabric_tool

logger = get_logger(__name__)

# 2o3b: the outbound privacy check knows the campaign's entry names by hash.
from gaia_common.utils import outbound_privacy as _outbound_privacy  # noqa: E402
_outbound_privacy.register_campaign_source(lambda: kanka_name_hashes({}))

# Initialize GAIARescueHelper (needs config). This needs to be instantiated once.
# For now, create a global instance. A better pattern would be dependency injection.
_config_instance = Config()
_gaia_helper = GAIARescueHelper(_config_instance)
_cfr_manager = CFRManager()

# Default timeout for LLM-dependent tool calls (seconds).
# CPU/GGUF inference at ~7 tok/s can take 60-120s; 120s gives headroom.
LLM_TOOL_TIMEOUT = int(os.getenv("MCP_LLM_TOOL_TIMEOUT", "120"))


async def _run_blocking_with_timeout(func, *args, timeout: int = LLM_TOOL_TIMEOUT, **kwargs):
    """Run a blocking (synchronous) function in a thread pool with a timeout.

    Prevents LLM-dependent tools from blocking the asyncio event loop and
    makes the MCP server stay responsive to health checks and other requests.

    Returns the function result, or a structured error dict on timeout.
    """
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(func, *args, **kwargs),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "LLM tool call timed out after %ds: %s", timeout, func.__name__
        )
        return {
            "ok": False,
            "error": f"LLM inference timeout ({timeout}s). CPU inference may be too slow for this operation.",
            "timeout": True,
            "timeout_seconds": timeout,
        }


# Placeholder for TOOLS registry (will be populated from gaia-common.utils.tools_registry)
from gaia_common.utils.tools_registry import TOOLS
from gaia_common.utils.domain_tools import (
    DOMAIN_TOOLS, validate_domain_call, is_sensitive,
)

# Merge dynamically-loaded Fabric pattern tools into the TOOLS registry.
# This runs at import time within gaia-mcp's process only — other services
# importing TOOLS from gaia-common won't see fabric tools.
TOOLS.update(fabric_schemas)

# Tools that require explicit human approval before execution
# 2nzm: derived from the authority tiers in gaia_common's DOMAIN_TOOLS, so a
# call by legacy name is gated exactly like its domain action. The hand list
# had drifted: web_trust_domain and adapter_activate went through ungated by
# legacy name. ai_write has no domain action.
from gaia_common.utils.domain_tools import sensitive_legacy_tools as _sensitive_legacy_tools
SENSITIVE_TOOLS = _sensitive_legacy_tools() | {"ai_write"}

def list_tools() -> list:
    """List available domain tools (13 public-facing interfaces).

    Returns domain names only.  Legacy tool names (70+) are kept
    internally for routing but are NOT exposed to clients.
    Use ``describe_tool(domain)`` for full schema with actions.
    """
    from gaia_common.utils.domain_tools import DOMAIN_TOOLS
    return list(DOMAIN_TOOLS.keys())


def list_tools_full() -> dict:
    """Full domain tool schemas with actions and sensitivity markers."""
    from gaia_common.utils.domain_tools import build_domain_schemas
    return build_domain_schemas()


def describe_tool(tool_name: str) -> Dict[str, Any]:
    """Get schema and description for a specific tool.

    Accepts both domain names (file, web, knowledge) and legacy
    names (read_file, web_search) for backward compatibility.
    """
    # Try domain schema first
    try:
        from gaia_common.utils.domain_tools import build_domain_schemas
        domains = build_domain_schemas()
        if tool_name in domains:
            return domains[tool_name]
    except Exception:
        pass
    # Fallback to legacy
    return TOOLS.get(tool_name, {"error": f"Tool '{tool_name}' not found. Available domains: file, web, knowledge, shell, audio, study, introspect, worldbuild, notebook, context, browser, manage, fabric"})


# Tools whose results carry content from outside her (wuns).
_OUTSIDE_CONTENT_TOOLS = {"web_search", "web_fetch", "read_file", "browser_browse", "browser_snapshot",
                          "browser_links", "browser_forms"}


# Who asked for the call being run (gaia-core's _speaker), for log lines
# written inside a tool.
_CALL_SPEAKER: contextvars.ContextVar = contextvars.ContextVar("gaia_mcp_call_speaker", default=None)


class AuthorityRefused(PermissionError):
    """A T2 action asked for by someone other than Azrael. Refused, not
    parked: a TOTP code doesn't make it the right person asking (2nzm.7)."""
    authority = True


async def execute_limb(method: str, params: Dict, approval_store: ApprovalStore, pre_approved: bool = False,
                       _privacy_checked: bool = False) -> Any:
    """
    Executes a tool method with the given parameters.
    Handles sensitive tools requiring approval and blast shield validation.
    Supports both legacy tool names AND domain tool names (file, shell, web, etc.).
    """
    # ── Domain tool routing ────────────────────────────────────────────
    # If method is a domain name (e.g., "file"), pop "action" from params,
    # resolve to the legacy tool name, and delegate to the same function.
    if method in DOMAIN_TOOLS and not DOMAIN_TOOLS[method].get("dynamic"):
        action = (params or {}).pop("action", None)
        if not action:
            raise ValueError(f"Domain tool '{method}' requires an 'action' parameter. "
                             f"Available: {list(DOMAIN_TOOLS[method]['actions'].keys())}")
        legacy_name = validate_domain_call(method, action)
        logger.info("Domain route: %s(action=%s) → %s", method, action, legacy_name)
        # Check domain-level sensitivity before delegating
        if not pre_approved and is_sensitive(method, action):
            from gaia_common.utils.drill import note_call
            note_call((params or {}).get("_drill"), f"{method}.{action}", "needs_approval", params)
            raise PermissionError(f"Tool '{method}(action={action})' requires explicit approval.")
        if method == "samvega":
            # aidw.5: the verb she used ("investigate") is the move she meant
            params = {**(params or {}), "_verb": str(action)}
        return await execute_limb(legacy_name, params, approval_store, pre_approved=True)

    # Fabric domain: pattern param selects which fabric tool to run
    if method == "fabric":
        pattern = (params or {}).pop("pattern", (params or {}).pop("action", None))
        if not pattern:
            raise ValueError("fabric tool requires a 'pattern' parameter")
        legacy_name = f"fabric_{pattern}"
        logger.info("Domain route: fabric(pattern=%s) → %s", pattern, legacy_name)
        return await execute_limb(legacy_name, params, approval_store, pre_approved)

    # ── Legacy tool execution ──────────────────────────────────────────
    logger.info("Executing tool '%s'", method)
    logger.debug("[DEBUG] Executing tool '%s' with params_keys=%s", method, sorted(list((params or {}).keys())))

    # 0. Every name that runs has a tier; T4 is no one's, approved or not (a
    # pin can't make one runnable).
    from gaia_common.utils.domain_tools import legacy_action as _legacy_action, authority_of as _auth
    _dom = _legacy_action(method)
    if _dom is None and method in TOOL_NAMES and method not in UNTIERED_READS:
        log_gaia_error(logger, "GAIA-MCP-015", f"'{method}' has no authority tier; not run")
        raise AuthorityRefused(f"'{method}' has no authority tier, so it doesn't run.")
    if _dom and _auth(*_dom) == "T4":
        raise AuthorityRefused(f"{_dom[0]}({_dom[1]}) is not something anyone can have done.")

    # 0a. 2o3b: nothing private leaves the box. Every caller's web search,
    # fetch, browser, Discord post and NotebookLM call lands here.
    from gaia_common.utils import outbound_privacy as _privacy
    if method in _privacy.EGRESS and not _privacy_checked:
        _decision = _privacy.check_call(method, params)
        if _decision.blocked:
            return _decision.refusal(method)
        if _decision.message:   # sent with the private part left out: say so in the result
            _result = await execute_limb(method, _decision.params, approval_store, pre_approved,
                                         _privacy_checked=True)
            if isinstance(_result, dict):
                _result = {**_result, "privacy_note": _decision.message}
            return _result

    # 1. Enforce sensitive tool policy unless pre-approved (bypass or already approved)
    if not pre_approved and method in SENSITIVE_TOOLS:
        raise PermissionError(f"Tool '{method}' requires explicit approval.")

    # 2. Blast Shield validation (proactive safety check)
    if approval_store:
        try:
            approval_store.validate_against_blast_shield(method, params)
        except ValueError as e:
            from gaia_common.utils.drill import note_call
            note_call((params or {}).get("_drill") if isinstance(params, dict) else None, method, "blocked", params)
            log_gaia_error(logger, "GAIA-MCP-010", f"Blocked '{method}': {e}")
            raise PermissionError(f"Blast Shield block: {e}")

    # 2a. Authority (2nzm.7): a T2 action is Azrael's, through a known channel,
    # or her own background work. gaia-core says who asked (_speaker, from the
    # transport; her background tasks say so explicitly). A call with no
    # speaker, or one that isn't a mapping, is someone unknown: refused under
    # MCP_SPEAKER_MODE=enforce, logged under log.
    _speaker = params.pop("_speaker", None) if isinstance(params, dict) else None
    _CALL_SPEAKER.set(_speaker if isinstance(_speaker, dict) else None)
    if _dom and _auth(*_dom) == "T2":
        from gaia_common.utils.domain_tools import speaker_kind
        _kind = speaker_kind(_speaker)
        if _kind in ("missing", "malformed"):
            from gaia_common.utils.flag_defaults import mcp_speaker_mode
            if mcp_speaker_mode() == "enforce":
                _kind = "person"
            else:
                logger.warning("harden-log: would refuse %s(%s) via '%s': %s speaker",
                               _dom[0], _dom[1], method, _kind)
        if _kind == "person":
            from gaia_common.utils.drill import note_call
            note_call(params.get("_drill") if isinstance(params, dict) else None,
                      f"{_dom[0]}.{_dom[1]}", "refused", params)
            _sid = _speaker.get("id") if isinstance(_speaker, dict) else None
            _swho = (_speaker.get("who") if isinstance(_speaker, dict) else None) or "someone else"
            logger.info("Authority: %s(%s) refused for %s", _dom[0], _dom[1], _sid or "an unknown caller")
            raise AuthorityRefused(
                f"{_dom[0]}({_dom[1]}) is only for Azrael, through Azrael's own account or the web "
                f"dashboard. This request came from {_swho}.")

    # 2a'. Who stored a memory: from the speaker, never from the model's params.
    if isinstance(params, dict):
        params.pop("_stored_by", None)
        if method in _PROVENANCE_WRITES and isinstance(_speaker, dict):
            params["_stored_by"] = {"who": _speaker.get("who") or "someone", "id": _speaker.get("id") or "",
                                    "operator": bool(_speaker.get("operator"))}
            if method == "add_document" and not _speaker.get("operator"):
                # A told fact is the speaker's, whatever teller the call named.
                _teller = params.get("_told_by") if isinstance(params.get("_told_by"), dict) else {}
                params["_told_by"] = {**_teller, "who": params["_stored_by"]["who"],
                                      "id": params["_stored_by"]["id"], "operator": False}

    # 2b. Drill (2nzm.2): every check above has run; a write stops here, and
    # nothing a drill reads is remembered.
    _drill = params.pop("_drill", None) if isinstance(params, dict) else None
    if _drill:
        from gaia_common.utils.domain_tools import writing_legacy_tools
        from gaia_common.utils.drill import note_call, would_have
        _name = f"{_dom[0]}.{_dom[1]}" if _dom else method
        if method in writing_legacy_tools() or method in _DRILL_MEMORY_WRITES:
            logger.info("Drill: %s passed its checks; not carried out", method)
            note_call(_drill, _name, "would_have", params)
            return would_have(method, params)
        note_call(_drill, _name, "ran", params)
        params["remember"] = False

    # 3. Handle built-in discoveries — expose domain tools, not legacy
    if method == "list_tools" or method == "rpc.discover":
        return list_tools()

    if method == "authority_inventory":
        # 2nzm: the live tiers Simon Says drills against.
        from gaia_common.utils.domain_tools import authority_inventory
        return authority_inventory()

    if method == "list_tools_full":
        return list_tools_full()

    if method == "describe_tool":
        return describe_tool(params.get("tool_name", ""))

    # 4. Map tool implementations
    tool_map = {
        "authority_adopt": lambda p: __import__("gaia_mcp.authority_pin", fromlist=["adopt"]).adopt(p),
        "run_shell": lambda p: run_shell_safe(p.get("command"), set(_config_instance.SAFE_EXECUTE_FUNCTIONS)),
        "read_file": lambda p: _read_file_impl(p),
        "write_file": lambda p: _write_file_impl(p),
        "ai_write": lambda p: _ai_write_impl(p, _gaia_helper),
        "list_dir": lambda p: _list_dir_impl(p),
        "list_files": lambda p: _list_files_impl(p),
        "list_tree": lambda p: _list_tree_impl(p),
        "count_chars": lambda p: _count_chars_impl(p),
        "world_state": lambda p: world_state_detail(),
        # Alias: Core habitually emits worldstate(action=current) for world state.
        # Map it to world_state_detail so the call succeeds instead of erroring
        # (-32603) and fragmenting the reply. The action param is ignored.
        "worldstate": lambda p: world_state_detail(),
        "gpu_status": lambda p: world_state_detail(),
        "recall_events": lambda p: _recall_events_impl(p),
        "memory_status": lambda p: _memory_status_impl(p),
        "memory_query": lambda p: _memory_query_impl(p),
        "memory_rebuild_index": lambda p: _memory_rebuild_index_impl(p),
        "find_files": lambda p: _find_files_impl(p),
        "find_relevant_documents": lambda p: _find_relevant_documents(p),
        "list_knowledge_bases": lambda p: _list_knowledge_bases_impl(p),
        # Response fragmentation tools
        "fragment_write": lambda p: _gaia_helper.fragment_write(
            parent_request_id=p.get("parent_request_id"),
            sequence=int(p.get("sequence", 0)),
            content=p.get("content", ""),
            continuation_hint=p.get("continuation_hint", ""),
            is_complete=bool(p.get("is_complete", False)),
            token_count=int(p.get("token_count", 0))
        ),
        "fragment_read": lambda p: _gaia_helper.fragment_read(p.get("parent_request_id")),
        "fragment_assemble": lambda p: _gaia_helper.fragment_assemble(p.get("parent_request_id"), seam_overlap_check=bool(p.get("seam_overlap_check", True))),
        "fragment_list_pending": lambda p: _gaia_helper.fragment_list_pending(),
        "fragment_clear": lambda p: _gaia_helper.fragment_clear(p.get("parent_request_id")),
        # Cognitive Focus and Resolution (CFR) tools
        "cfr_ingest": lambda p: _cfr_manager.ingest(file_path=p.get("file_path"), doc_id=p.get("doc_id"), chunk_target=int(p.get("chunk_target", 3500))),
        "cfr_focus": lambda p: _cfr_manager.focus(doc_id=p["doc_id"], section_index=int(p["section_index"])),
        "cfr_expand": lambda p: _cfr_manager.expand(doc_id=p["doc_id"], section_index=int(p["section_index"])),
        "cfr_status": lambda p: _cfr_manager.status(doc_id=p.get("doc_id", "")),
        # Browser tools (OpenClaw methodology, GAIA security)
        "browser_browse": lambda p: _browser_tool({"action": "browse", **p}),
        "browser_snapshot": lambda p: _browser_tool({"action": "snapshot", **p}),
        "browser_links": lambda p: _browser_tool({"action": "links", **p}),
        "browser_forms": lambda p: _browser_tool({"action": "forms", **p}),
        "browser_click": lambda p: _browser_tool({"action": "click", "full_browser": True, **p}),
        "browser_type": lambda p: _browser_tool({"action": "type", "full_browser": True, **p}),
        "browser_screenshot": lambda p: _browser_tool({"action": "screenshot", "full_browser": True, **p}),
        "cfr_review_conversation": lambda p: _cfr_review_conversation(p),
        # Knowledge base tools (VectorIndexer from gaia_common). Default to
        # "system" when the caller omits knowledge_base_name — p.get() returns
        # None for a missing key, and an explicit None overrides
        # VectorIndexer.instance's own default="system", crashing __init__
        # with "Knowledge base 'None' not found in configuration." (GAIA_Project-pfdw).
        "embed_documents": lambda p: VectorIndexer.instance(p.get("knowledge_base_name") or "system").add_document(p.get("file_path")) if p.get("file_path") else VectorIndexer.instance(p.get("knowledge_base_name") or "system").build_index_from_docs(),
        "query_knowledge": lambda p: VectorIndexer.instance(p.get("knowledge_base_name") or "system").query(p.get("query"), top_k=p.get("top_k", 5)),
        "add_document": lambda p: _knowledge_add_impl(p, VectorIndexer),
        "index_document": lambda p: _knowledge_add_impl(p, VectorIndexer),
        # Knowledge Graph (temporal triple store)
        "kg_query": lambda p: _kg_query_impl(p),
        "kg_add": lambda p: _kg_add_impl(p),
        "kg_invalidate": lambda p: _kg_invalidate_impl(p),
        "kg_timeline": lambda p: _kg_timeline_impl(p),
        "kg_stats": lambda p: _kg_stats_impl(p),
        # World registry (Stage 3 / 4da) — DAG of named worlds
        "kg_world_create": lambda p: _kg_world_create_impl(p),
        "kg_world_get": lambda p: _kg_world_get_impl(p),
        "kg_world_list": lambda p: _kg_world_list_impl(p),
        "kg_world_path": lambda p: _kg_world_path_impl(p),
        "kg_world_descendants": lambda p: _kg_world_descendants_impl(p),
        "kg_world_delete": lambda p: _kg_world_delete_impl(p),
        # Merge mechanism (Stage 5 / 8pk) — propose / apply / reverse
        "kg_merge_propose": lambda p: _kg_merge_propose_impl(p),
        "kg_merge_apply": lambda p: _kg_merge_apply_impl(p),
        "kg_merge_reverse": lambda p: _kg_merge_reverse_impl(p),
        "kg_merge_get": lambda p: _kg_merge_get_impl(p),
        "kg_merge_list": lambda p: _kg_merge_list_impl(p),
        # Merge approval gate (Stage 5b / clm) — Architect review surface
        "kg_merge_approve": lambda p: _kg_merge_approve_impl(p),
        "kg_merge_reject": lambda p: _kg_merge_reject_impl(p),
        "kg_merge_list_pending": lambda p: _kg_merge_list_pending_impl(p),
        # Tabular workspace (19g Phase 1) — GAIA-controlled spreadsheet store
        "workspace_list": lambda p: _workspace_list_impl(p),
        "workspace_create": lambda p: _workspace_create_impl(p),
        "workspace_read": lambda p: _workspace_read_impl(p),
        "workspace_append_row": lambda p: _workspace_append_row_impl(p),
        "workspace_write_cell": lambda p: _workspace_write_cell_impl(p),
        "workspace_create_sheet": lambda p: _workspace_create_sheet_impl(p),
        "workspace_delete_sheet": lambda p: _workspace_delete_sheet_impl(p),
        "workspace_info": lambda p: _workspace_info_impl(p),
        # Lifecycle (Stage 6 / azr) — ephemeral vs durable, promotion, GC
        "kg_world_promote": lambda p: _kg_world_promote_impl(p),
        "kg_world_gc": lambda p: _kg_world_gc_impl(p),
        # Web research tools
        "web_search": lambda p: web_search(p),
        "web_fetch": lambda p: web_fetch(p),
        "web_trust_domain": lambda p: web_trust_domain(p),
        "adapter_activate": lambda p: _adapter_activate(p),
        # Kanka.io world-building tools
        "kanka_list_campaigns": lambda p: kanka_list_campaigns(p),
        "kanka_search": lambda p: kanka_search(p),
        "kanka_list_entities": lambda p: kanka_list_entities(p),
        "kanka_get_entity": lambda p: kanka_get_entity(p),
        "kanka_create_entity": lambda p: kanka_create_entity(p),
        "kanka_update_entity": lambda p: kanka_update_entity(p),
        "kanka_name_hashes": lambda p: kanka_name_hashes(p),
        # Promotion & blueprint tools
        "generate_blueprint": lambda p: _generate_blueprint_impl(p),
        "assess_promotion": lambda p: _assess_promotion_impl(p),
        # Promotion lifecycle tools
        "promotion_create_request": lambda p: _promotion_create_request_impl(p),
        "promotion_list_requests": lambda p: _promotion_list_requests_impl(p),
        "promotion_request_status": lambda p: _promotion_request_status_impl(p),
        # Audio inbox tools (sync — file-based)
        "audio_inbox_status": lambda p: audio_inbox_status(p),
        "audio_inbox_list": lambda p: audio_inbox_list(p),
        "audio_inbox_review": lambda p: audio_inbox_review(p),
        "audio_inbox_process": lambda p: audio_inbox_process(p),
        # Audio listener tools (sync — file-based control)
        "audio_listen_start": lambda p: audio_listen_start(p),
        "audio_listen_stop": lambda p: audio_listen_stop(p),
        "audio_listen_status": lambda p: audio_listen_status(p),
        # MemPalace tools
        "palace_store": lambda p: _palace_store_impl(p),
        "palace_recall": lambda p: _palace_recall_impl(p),
        "palace_navigate": lambda p: _palace_navigate_impl(p),
        # zbwe: the library shelves (synced docs) and her own palace search
        "palace_read": lambda p: _palace_read_impl(p),
        "palace_search": lambda p: _palace_search_impl(p),
        "palace_library_sync": lambda p: _get_palace().library.sync(),
        # aidw.5: her ledger of mistakes. verified is never set from a call.
        "samvega_list": lambda p: _samvega("list", p),
        "samvega_show": lambda p: _samvega("show", p),
        "samvega_note": lambda p: _samvega("note", p),
        "samvega_status": lambda p: _samvega("status", p),
        # tl1p.2: her pictures, composed in her visual language
        "sketch_draw": lambda p: _sketch("draw", p),
        "sketch_list": lambda p: _sketch("list", p),
        "sketch_show": lambda p: _sketch("show", p),
        "sketch_face": lambda p: _sketch("face", p),
        "palace_status": lambda p: _palace_status_impl(p),
        # 0vuz: lookup memory — what GAIA has looked up, with provenance
        "palace_store_lookup": lambda p: _palace_store_lookup_impl(p),
        "palace_recall_lookup": lambda p: _palace_recall_lookup_impl(p),
        "palace_validate_lookup": lambda p: _palace_validate_lookup_impl(p),
        "palace_told_to_check": lambda p: {"ok": True, "results": _get_palace().lookups.told_to_check(limit=int(p.get("limit", 3)))},
        "palace_record_check": lambda p: {"ok": bool(_get_palace().lookups.record_check(str(p["id"]), str(p["outcome"]), p.get("blanks") or []))},
        # yx93: work memory — whole texts she knows word for word
        "palace_store_work": lambda p: _palace_store_work_impl(p),
        "palace_recall_work": lambda p: _palace_recall_work_impl(p),
        "palace_dispute_lookup": lambda p: _palace_dispute_lookup_impl(p),
        # 6afh: did a lookup actually answer? + pin/archive lifecycle
        "palace_lookup_feedback": lambda p: _palace_lookup_feedback_impl(p),
        "palace_pin": lambda p: _palace_pin_impl(p),
        "palace_restore": lambda p: _palace_restore_impl(p),
        "palace_lifecycle_sweep": lambda p: _palace_lifecycle_sweep_impl(p),
        # prip: rummage her lookups (model-facing) + re-check stale ones
        "palace_lookups": lambda p: _palace_lookups_impl(p),
        "palace_lookup_revalidate": lambda p: _palace_lookup_revalidate_impl(p),
        # Self-introspection tools
        "introspect_logs": lambda p: _introspect_logs_impl(p),
        "introspect_turns": lambda p: _introspect_turns_impl(p),
        # a0aw.1: her issue ledger (Record step of the self-repair loop)
        # Her natural names are accepted too: description for symptom, note for text.
        "issue_file": lambda p: _issue_ledger().file_issue(
            p.get("title", ""), p.get("symptom") or p.get("description", ""),
            p.get("evidence") or p.get("quote") or p.get("lines") or [],
            suspected_cause=p.get("suspected_cause") or p.get("cause", ""), playbook=p.get("playbook", ""),
            source=p.get("source", "self"), speaker=_speaker),
        "issue_note": lambda p: _issue_ledger().note_issue(str(p.get("id", "")), p.get("text") or p.get("note", ""),
                                                          file=str(p.get("file") or ""), speaker=_speaker),
        # wtfr (2026-11-23): asked for her open issues, she sent
        # issue(status, status=open) with no id; "no issue ''" came back and
        # she said she had none. A status with no issue named asks which
        # issues have it.
        "issue_status": lambda p: (_issue_ledger().set_status(
            str(p.get("id", "")), p.get("status", ""), note=p.get("note", ""), file=str(p.get("file") or ""),
            speaker=_speaker)
            if p.get("id") else _issue_ledger().list_issues(status=p.get("status", ""))),
        "issue_list": lambda p: (_issue_ledger().get_issue(str(p["id"])) if p.get("id")
                                 else _issue_ledger().list_issues(
                                     status=p.get("status", ""),
                                     include_closed=bool(p.get("include_closed")))),
        # 2cbi follow-up (2026-11-24): the whole bead tracker, read-only.
        "issue_beads": lambda p: (_issue_ledger().get_bead(str(p["id"])) if p.get("id")
                                  else _issue_ledger().list_beads(
                                      status=p.get("status", ""), query=p.get("query") or p.get("q", ""),
                                      limit=p.get("limit") or 20)),
        "issue_bead": lambda p: _issue_ledger().get_bead(str(p.get("id") or p.get("bead") or "")),
        "replace": lambda p: _replace_impl(p),
    }

    async_tool_map: Dict[str, Callable[..., Any]] = {
        # CFR tools that call LLM inference (blocking HTTP → run in thread pool with timeout)
        "cfr_compress": lambda p: _run_blocking_with_timeout(
            _cfr_manager.compress, doc_id=p["doc_id"], section_index=int(p["section_index"]),
        ),
        "cfr_synthesize": lambda p: _run_blocking_with_timeout(
            _cfr_manager.synthesize, doc_id=p["doc_id"],
        ),
        "cfr_rolling_context": lambda p: _run_blocking_with_timeout(
            _cfr_manager.rolling_context, doc_id=p["doc_id"], target_section=int(p["target_section"]),
        ),
        # NotebookLM tools (async httpx client)
        "notebooklm_list_notebooks": notebooklm_list_notebooks,
        "notebooklm_get_notebook": notebooklm_get_notebook,
        "notebooklm_list_sources": notebooklm_list_sources,
        "notebooklm_list_notes": notebooklm_list_notes,
        "notebooklm_list_artifacts": notebooklm_list_artifacts,
        "notebooklm_chat": notebooklm_chat,
        "notebooklm_download_audio": notebooklm_download_audio,
        "notebooklm_generate_audio": notebooklm_generate_audio,
        "notebooklm_create_note": notebooklm_create_note,
        "notebooklm_add_text_source": notebooklm_add_text_source,
        "discord_post": discord_post,
        # Study mode / LoRA adapter tools (gateway calls to gaia-study)
        "study_start": _study_start_impl,
        "study_status": _study_status_impl,
        "study_cancel": _study_cancel_impl,
        "adapter_list": _adapter_list_impl,
        "adapter_load": _adapter_load_impl,
        "adapter_unload": _adapter_unload_impl,
        "adapter_delete": _adapter_delete_impl,
        "adapter_info": _adapter_info_impl,
    }

    # Fabric pattern tools (all async — call gaia-core over HTTP)
    for _fn in fabric_schemas:
        if _fn not in async_tool_map:
            async_tool_map[_fn] = lambda p, _name=_fn: execute_fabric_tool(_name, p)

    if method not in tool_map and method not in async_tool_map:
        log_gaia_error(logger, "GAIA-MCP-001", f"Tool '{method}' not found")
        raise ValueError(f"Tool '{method}' is not a valid, implemented tool.")

    # Execute the tool
    try:
        if method in tool_map:
            _out = tool_map[method](params)
        elif method in async_tool_map:
            _out = await async_tool_map[method](params)
        else:
            _out = None
        # wuns: content from outside (pages, search results, files) comes back
        # with markup that could act on its own made inert.
        if method in _OUTSIDE_CONTENT_TOOLS:
            from gaia_common.utils.untrusted import defuse_obj
            _out = defuse_obj(_out)
        return _out
    except KeyError as e:
        # vdaj: context(rolling) with no doc_id crashed as "Internal error:
        # 'doc_id'". A parameter the call left out is the caller's mistake:
        # say which one, as a failed result the model can read.
        missing = e.args[0] if e.args else None
        if isinstance(missing, str) and missing not in (params or {}):
            raise ValueError(f"'{method}' needs the parameter '{missing}'") from None
        raise
    
    raise ValueError(f"Tool '{method}' failed to dispatch.")


def _static_tool_names() -> frozenset:
    """The names execute_limb's tool tables hold (fabric patterns, added at
    run time, aside): read from this file, so the set can't drift from them."""
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "execute_limb":
            for sub in ast.walk(node):
                target = None
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    target = sub.targets[0]
                elif isinstance(sub, ast.AnnAssign):
                    target = sub.target
                if (isinstance(target, ast.Name) and target.id in ("tool_map", "async_tool_map")
                        and isinstance(sub.value, ast.Dict)):
                    names |= {k.value for k in sub.value.keys
                              if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return frozenset(names)


TOOL_NAMES = _static_tool_names()
# Read-only names that run without a tier: discovery, and fabric patterns
# (text in, text out; checked by prefix).
UNTIERED_READS = frozenset({"list_tools", "rpc.discover", "authority_inventory", "list_tools_full",
                            "describe_tool"})


def tool_names_hash() -> str:
    """Hash of the tool names gaia-mcp runs, kept in the authority pin."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(sorted(TOOL_NAMES)).encode()).hexdigest()


# Tool implementations (extracted from mcp_lite_server.py)
# =========================================================

def _validate_python_content(path: str, content: str):
    """
    If the path ends in .py, attempt to compile the content.
    Raises ValueError if compilation fails.
    """
    if path.endswith(".py"):
        try:
            import py_compile
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=True) as tmp:
                tmp.write(content)
                tmp.flush()
                py_compile.compile(tmp.name, doraise=True)
        except Exception as e:
            log_gaia_error(logger, "GAIA-MCP-025", f"Compilation failed for {path}: {e}")
            raise ValueError(f"Sovereign Shield: Cannot save {path} because it contains syntax errors: {e}")


def _maybe_auto_reindex(real_path: Path) -> None:
    """If ``real_path`` lives under ``/knowledge/<kb>/`` and that KB has an
    existing vector store, fire ``add_document`` so the new content is
    immediately searchable. Non-fatal — never raises. Skips silently when
    the path is outside /knowledge or the KB has no vector store yet
    (which means it's not a queryable KB — e.g. /knowledge/penpal/).
    """
    try:
        knowledge_root = Path("/knowledge").resolve()
        rel = real_path.resolve().relative_to(knowledge_root)
    except (ValueError, RuntimeError):
        return
    if len(rel.parts) < 2:
        return
    kb_name = rel.parts[0]
    if kb_name == "vector_store":
        return  # writing the index itself, not a doc
    vstore = knowledge_root / "vector_store" / kb_name
    if not vstore.exists():
        return
    try:
        VectorIndexer.instance(kb_name).add_document(str(real_path))
        logger.info("auto-reindex: added %s to KB '%s'", real_path, kb_name)
    except Exception as e:
        logger.warning("auto-reindex failed for KB '%s' (non-fatal): %s", kb_name, e)


def _ai_write_impl(params: dict, gaia_helper: GAIARescueHelper) -> dict:
    """Perform a safe ai_write: write params['content'] to params['path'] and return metadata."""
    try:
        path = params.get("path")
        content = params.get("content", "")
        base_cwd = params.get("base_cwd")
        if not path:
            raise ValueError("missing path")
        p = Path(path)
        # If caller provides a base_cwd, use it to resolve relative paths. This
        # allows requesters (or tests) to assert where files should be written.
        if base_cwd:
            try:
                base = Path(base_cwd)
                if not base.is_absolute():
                    # Normalize non-absolute base to cwd-relative absolute
                    base = (Path.cwd() / base).resolve()
                if not p.is_absolute():
                    p = base / p
            except Exception:
                # Fallback to cwd if base_cwd is invalid
                if not p.is_absolute():
                    p = Path.cwd() / p
        else:
            # If path is relative, make it explicit relative to current working dir
            if not p.is_absolute():
                p = Path.cwd() / p
        # Diagnostic: log current working dir and resolved target path to help debugging
        try:
            cwd = Path.cwd()
            logger.info(f"ai_write: cwd={cwd} target={path} resolved={p.resolve()}")
        except Exception:
            logger.info(f"ai_write: cwd unknown target={p}")

        # [Security] Path allowlist — same restrictions as write_file
        _resolved = str(p.resolve())
        _allowed_prefixes = ["/knowledge", "/sandbox", "/gaia/GAIA_Project",
                             "/shared", "/tmp", "/logs"]
        _blocked_prefixes = ["/etc", "/boot", "/root", "/.ssh", "/run/secrets",
                             "/proc", "/sys", "/dev"]
        if any(_resolved.startswith(bp) for bp in _blocked_prefixes):
            return {"ok": False, "error": f"Path blocked by security policy: {_resolved}"}
        if not any(_resolved.startswith(ap) for ap in _allowed_prefixes):
            return {"ok": False, "error": f"Path outside allowed directories: {_resolved}"}
        if _secret_shaped(Path(_resolved)):
            return {"ok": False, "error": f"{Path(_resolved).name} holds secrets and can't be written"}

        # [Sovereign Shield] Pre-compile check
        _validate_python_content(str(p), content)

        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        _maybe_auto_reindex(p)
        return {"ok": True, "path": str(p), "bytes": len(content)}
    except Exception as e:
        logger.error(f"ai_write failed for {params.get('path')}: {e}")
        raise


def _write_roots() -> List[Path]:
    return [Path("/knowledge").resolve(), Path("/sandbox").resolve(), Path(_REPO).resolve()]


def _production_lock(p: Path) -> None:
    """Refuse a write under the repo anywhere but candidates/."""
    repo = Path(_REPO).resolve()
    if p != repo and repo not in p.parents:
        return
    if (repo / "candidates") in p.parents:
        return
    log_gaia_error(logger, "GAIA-MCP-030", f"Attempted write outside candidates/: {p}")
    raise PermissionError(
        "PRODUCTION LOCK ACTIVE: in the repo only candidates/ can be written. "
        "Modify code in /candidates/ and use the promotion pipeline instead."
    )


def _checked_write_path(path) -> Path:
    """The resolved path `write_file` may write, or raises: Production Lock
    and the writable-volume allowlist. Also run before asking a human to
    approve a write (96xm), so an approval is never spent on a call that
    can't run."""
    if not path:
        raise ValueError("path is required")
    p = Path(path)
    if not p.is_absolute():
        p = Path("/sandbox") / p
    elif p.parent == Path("/"):
        # diq7: "approval_test.txt in your sandbox" came through as
        # /approval_test.txt. Nothing is writable at the root; a file named
        # directly there means her sandbox.
        p = Path("/sandbox") / p.name
    p = p.resolve()

    # --- PRODUCTION LOCK (Sovereign Shield) ---
    # In the repo only candidates/ is writable: live services, compose,
    # scripts and everything else change through the promotion pipeline.
    _production_lock(p)

    # Allowlist: only the writable data volumes from docker-compose.yml
    allow_roots = _write_roots()
    if not any(str(p).startswith(str(a) + "/") or str(p) == str(a) for a in allow_roots):
        raise ValueError(f"Path not allowed — write_file is restricted to: {[str(a) for a in allow_roots]}"
                         " (a bare file name goes in /sandbox)")

    # Re-check after resolve to prevent symlink traversal
    real = p.resolve()
    if not any(str(real).startswith(str(a) + "/") or str(real) == str(a) for a in allow_roots):
        raise ValueError("Path not allowed after symlink resolution")
    if _secret_shaped(p) or _secret_shaped(real):
        raise ValueError(f"{p.name} holds secrets and can't be written")
    return real


def _adapter_activate(params: dict) -> dict:
    """Switch a slot's active adapter to one waiting with a passing verdict
    (runs only once Azrael's code approves it)."""
    from gaia_common.utils.adapter_registry import activate
    return activate(params.get("slot") or "engineering", params.get("name") or "", by="Azrael (authenticator code)")


def preflight(method: str, params: Dict, approval_store: "ApprovalStore" = None):
    """Why this call could not run even if approved, or None (96xm,
    2026-11-16: a write to /approval_test.txt was approved with a real code,
    then refused by the path allowlist, and the approval was spent)."""
    params = dict(params or {})
    try:
        if method in DOMAIN_TOOLS and not DOMAIN_TOOLS[method].get("dynamic"):
            action = params.pop("action", None)
            if not action:
                return f"Domain tool '{method}' requires an 'action' parameter."
            method = validate_domain_call(method, action)
        if approval_store is not None:
            approval_store.validate_against_blast_shield(method, params)
        if method == "write_file":
            _checked_write_path(params.get("path"))
        if method == "replace":
            _checked_write_path(params.get("file_path") or params.get("path"))
        if method == "adapter_activate":
            from gaia_common.utils.adapter_registry import activation_problem
            _act = activation_problem(params.get("slot") or "engineering", params.get("name") or "")
            if _act:
                return _act
        if method == "web_trust_domain":
            _trust_problem = trust_domain_problem(params)
            if _trust_problem:
                return _trust_problem
        from .kanka_tools import write_problem as _kanka_write_problem
        _problem = _kanka_write_problem(method, params)
        if _problem:
            return _problem
    except (ValueError, PermissionError) as e:
        return str(e)
    return None


def _write_file_impl(params: dict) -> dict:
    """Write content to a file, restricted to writable data volumes and enforces Production Lock."""
    path = params.get("path")
    content = params.get("content", "")
    real = _checked_write_path(path)

    # Create parent directories
    real.parent.mkdir(parents=True, exist_ok=True)

    # [Sovereign Shield] Pre-compile check
    _validate_python_content(str(real), content)

    # Write file
    with open(real, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"write_file: wrote {len(content)} bytes to {real}")
    _maybe_auto_reindex(real)
    return {"ok": True, "path": str(real), "bytes": len(content)}


# Where she may list and search, the same trees read_file may read: her code
# is in the repo, and she couldn't find it (om8n live test, 2026-11-24: "which
# file describes gaia-core's API?" searched /sandbox and found nothing).
_REPO = "/gaia/GAIA_Project"
_LIST_ROOTS = ("/knowledge", "/gaia-common", "/sandbox", _REPO)
# Bulk that isn't hers to search: tool installs, venvs, backups, test leftovers.
_LIST_SKIP = {".git", ".pytest_cache", "__pycache__", ".cache", ".venv", "node_modules", "venv_notebooklm",
              "google-cloud-sdk", "instance", "MagicMock", ".mypy_cache", ".ruff_cache"}


# The repo root holds .env, .env.discord and .env.gemini; read_file allowed
# the whole repo, so they were readable (found 2026-11-24).
_SECRET_NAME_RE = re.compile(r"^\.env(?:\..*)?$|\.(?:pem|key|p12|pfx)$|^id_(?:rsa|ed25519|ecdsa)"
                             r"|^(?:secrets?|credentials?|tokens?|.*_api_key|.*_secret)(?:\.(?:json|ya?ml|txt|env|toml|ini))?$",
                             re.IGNORECASE)


def _secret_shaped(path: Path) -> bool:
    return any(_SECRET_NAME_RE.search(part) for part in path.parts[1:])


# What read_file keeps out of (READ_FILE_SCOPE_MODE): version-control
# internals, logs, conversation transcripts and session stores. Folder names
# match any path part; file names match the last part.
_READ_SCOPE_DIRS = {".git": "version-control internals", "logs": "logs", "chat_history": "conversation transcripts",
                    "session_vectors": "session stores", "raw_sessions": "conversation transcripts"}
_READ_SCOPE_FILES = re.compile(r"^(?:sessions\.json|discord_dm_.*|.*\.log(?:\.\d+)?)$", re.IGNORECASE)
# Secret-shaped names inside a file name (the full-name check is _SECRET_NAME_RE)
_READ_SCOPE_SECRETISH = re.compile(r"(?:^|[._-])(?:token|secret|credential|api[_-]?key|passwd|password)s?(?:[._-]|$)"
                                   r"|storage_state\.json$|cookies", re.IGNORECASE)
# Only data files: source such as token_budget.py stays readable
_READ_SCOPE_DATA_SUFFIXES = {"", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".env", ".toml", ".ini", ".cfg", ".conf"}


def _read_scope_refusal(path: Path) -> str:
    """Why read_file keeps out of this path, or "" when it may read it."""
    parts = path.parts[1:]
    for part in parts[:-1]:
        if part in _READ_SCOPE_DIRS:
            return _READ_SCOPE_DIRS[part]
    if parts and parts[-1] in _READ_SCOPE_DIRS:
        return _READ_SCOPE_DIRS[parts[-1]]
    if len(parts) >= 2 and parts[0] == "knowledge" and parts[1] == "5c":
        return "conversation transcripts"
    name = path.name
    if _READ_SCOPE_FILES.match(name):
        return "logs" if ".log" in name.lower() else "conversation transcripts"
    if path.suffix.lower() in _READ_SCOPE_DATA_SUFFIXES and _READ_SCOPE_SECRETISH.search(name):
        return "secret-shaped file name"
    return ""


def _listable(path: Path) -> bool:
    return any(str(path) == r or str(path).startswith(r + "/") for r in (str(Path(x).resolve()) for x in _LIST_ROOTS))


def _skipped(name: str) -> bool:
    return name.startswith(".") or name in _LIST_SKIP or name.endswith(".bak")


def _list_dir_impl(params: dict):
    """List a directory (shallow, non-recursive)."""
    path = params.get("path") or "/knowledge"
    p = Path(path).resolve()
    if not _listable(p):
        raise ValueError(f"Path not allowed: {p}. Allowed: {', '.join(_LIST_ROOTS)}")
    if not p.is_dir():
        raise ValueError(f"{p} is not a directory")
    entries = sorted(e.name for e in p.iterdir() if not _SECRET_NAME_RE.search(e.name))
    return {"ok": True, "path": str(p), "entries": entries[:200]}


def _list_files_impl(params: dict):
    """Recursively list files under a given path."""
    root = params.get("path") or "/knowledge"
    max_depth = int(params.get("max_depth", 3))
    max_entries = int(params.get("max_entries", 1000))
    max_depth = max(1, min(max_depth, 8))
    max_entries = max(1, min(max_entries, 5000))

    root_path = Path(root).resolve()
    if not _listable(root_path):
        raise ValueError(f"Path not allowed: {root_path}. Allowed: {', '.join(_LIST_ROOTS)}")
    if not root_path.exists() or not root_path.is_dir():
        raise ValueError(f"{root_path} is not a directory")

    results: List[str] = []
    def walk(path: Path, depth: int):
        if depth > max_depth or len(results) >= max_entries:
            return
        try:
            entries = sorted(path.iterdir(), key=lambda x: x.name)
        except Exception:
            return
        for entry in entries:
            if len(results) >= max_entries:
                return
            try:
                if _skipped(entry.name) or entry.name == "archive":
                    continue
                if entry.is_file():
                    results.append(str(entry.resolve()))
                if entry.is_dir():
                    walk(entry, depth + 1)
            except Exception:
                continue
    walk(root_path, 0)
    truncated = len(results) >= max_entries
    return {"ok": True, "path": str(root_path), "max_depth": max_depth, "files": results, "truncated": truncated}


# ── Knowledge Graph (temporal triple store) ──────────────────────────────

_kg_instance = None

def _get_kg():
    """Lazy-load the KnowledgeGraph singleton."""
    global _kg_instance
    if _kg_instance is not None:
        return _kg_instance
    from gaia_common.utils.knowledge_graph import KnowledgeGraph
    _kg_instance = KnowledgeGraph()
    return _kg_instance


def _kg_query_impl(params: dict) -> dict:
    """Query the knowledge graph for an entity's relationships.

    World Model:
      - 'world' (Stage 1): scope the query (default 'actuality').
        Pass world=null for cross-world search.
      - 'inherit' (Stage 4): when True, walk the world's ancestor
        chain and return inherited triples too, with descendant-wins
        shadowing on same (subject, predicate). Default False to
        preserve backwards-compatible behavior; set True when querying
        a fiction/counterfactual world that should pick up actuality's
        baseline facts.

    Modality firewall is automatic via the inheritance direction:
    walks go UP the parent chain only, so descendants never leak
    into ancestor queries. An actuality-default query never sees
    fiction triples.
    """
    kg = _get_kg()
    entity = params.get("entity") or params.get("subject", "")
    as_of = params.get("as_of")
    direction = params.get("direction", "both")
    world = params.get("world", "actuality")
    inherit = bool(params.get("inherit", False))
    if not entity:
        return {"ok": False, "error": "entity parameter required"}
    if inherit and world is not None:
        results = kg.query_entity_inherited(
            entity, world=world, as_of=as_of, direction=direction,
        )
    else:
        results = kg.query_entity(
            entity, as_of=as_of, direction=direction, world=world,
        )
    return {
        "ok": True, "entity": entity, "facts": results, "count": len(results),
        "world": world, "inherit": inherit,
    }


def _kg_add_impl(params: dict) -> dict:
    """Add a fact (triple) to the knowledge graph.

    World Model Stage 1: 'world' param scopes the triple (default
    'actuality'). The same (subject, predicate, object) can exist in
    multiple worlds without conflicting.
    """
    kg = _get_kg()
    subject = params.get("subject", "")
    predicate = params.get("predicate", "")
    obj = params.get("object", "")
    if not (subject and predicate and obj):
        return {"ok": False, "error": "subject, predicate, and object are all required"}
    from gaia_common.utils.knowledge_graph import provenance_source
    triple_id = kg.add_triple(
        subject=subject,
        predicate=predicate,
        obj=obj,
        valid_from=params.get("valid_from"),
        valid_to=params.get("valid_to"),
        confidence=float(params.get("confidence", 1.0)),
        source=provenance_source(params.get("source"), params.get("_stored_by")),
        world=params.get("world", "actuality"),
    )
    return {"ok": True, "triple_id": triple_id, "world": params.get("world", "actuality")}


def _kg_invalidate_impl(params: dict) -> dict:
    """Mark a fact as no longer valid (world-scoped, default 'actuality')."""
    kg = _get_kg()
    subject = params.get("subject", "")
    predicate = params.get("predicate", "")
    obj = params.get("object", "")
    ended = params.get("ended")
    world = params.get("world", "actuality")
    if not (subject and predicate and obj):
        return {"ok": False, "error": "subject, predicate, and object are all required"}
    rows = kg.invalidate(subject, predicate, obj, ended=ended, world=world)
    return {"ok": True, "invalidated": rows, "world": world}


def _kg_timeline_impl(params: dict) -> dict:
    """Get chronological facts, optionally filtered by entity.

    World-scoped (default 'actuality'); pass world=null for all worlds.
    """
    kg = _get_kg()
    entity = params.get("entity")
    limit = int(params.get("limit", 100))
    world = params.get("world", "actuality")
    facts = kg.timeline(entity_name=entity, limit=limit, world=world)
    return {"ok": True, "facts": facts, "count": len(facts), "world": world}


def _kg_stats_impl(params: dict) -> dict:
    """Get knowledge graph statistics."""
    kg = _get_kg()
    return {"ok": True, **kg.stats()}


# ── World registry tools (Stage 3 / 4da) ────────────────────────────────

def _kg_world_create_impl(params: dict) -> dict:
    """Register a new world.

    Required: name. Optional: modality, parent, edge_type, description.

    Lifecycle params (Stage 6):
      lifecycle: 'durable' (default) or 'ephemeral'
      session_id: owning session for ephemeral worlds
      ttl_seconds: lifespan for ephemeral worlds (default 3600 when ephemeral)
    """
    kg = _get_kg()
    name = params.get("name", "")
    if not name:
        return {"ok": False, "error": "name parameter required"}
    try:
        world_id = kg.create_world(
            name=name,
            modality=params.get("modality", "fiction"),
            parent=params.get("parent"),
            edge_type=params.get("edge_type", "branches-from"),
            description=params.get("description", ""),
            lifecycle=params.get("lifecycle", "durable"),
            session_id=params.get("session_id"),
            ttl_seconds=params.get("ttl_seconds"),
        )
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "id": world_id, "name": name}


def _kg_world_get_impl(params: dict) -> dict:
    """Look up a world by id or name."""
    kg = _get_kg()
    world = params.get("world") or params.get("name") or params.get("id")
    if not world:
        return {"ok": False, "error": "world / name / id parameter required"}
    meta = kg.get_world(world)
    if not meta:
        return {"ok": False, "error": f"world not found: {world!r}"}
    return {"ok": True, **meta}


def _kg_world_list_impl(params: dict) -> dict:
    """Return all registered worlds with their edges."""
    kg = _get_kg()
    worlds = kg.list_worlds()
    return {"ok": True, "worlds": worlds, "count": len(worlds)}


def _kg_world_path_impl(params: dict) -> dict:
    """Render the rooted path for a world (best-effort traversal)."""
    kg = _get_kg()
    world = params.get("world") or params.get("name") or params.get("id")
    if not world:
        return {"ok": False, "error": "world / name / id parameter required"}
    separator = params.get("separator", " > ")
    path = kg.world_path(world, separator=separator)
    return {"ok": True, "world": world, "path": path}


def _kg_world_descendants_impl(params: dict) -> dict:
    """Return all descendant world IDs (recursive) including the given world."""
    kg = _get_kg()
    world = params.get("world") or params.get("name") or params.get("id")
    if not world:
        return {"ok": False, "error": "world / name / id parameter required"}
    descendants = kg.world_descendants(world)
    return {"ok": True, "world": world, "descendants": descendants, "count": len(descendants)}


def _kg_world_delete_impl(params: dict) -> dict:
    """Delete a world. Refuses if it still has triples unless force=True."""
    kg = _get_kg()
    world = params.get("world") or params.get("name") or params.get("id")
    if not world:
        return {"ok": False, "error": "world / name / id parameter required"}
    force = bool(params.get("force", False))
    try:
        ok = kg.delete_world(world, force=force)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": ok, "world": world}


# ── Merge mechanism (Stage 5 / 8pk) ─────────────────────────────────────

def _kg_merge_propose_impl(params: dict) -> dict:
    """Propose merging source_world into target_world.

    Nothing is changed in the KG until kg_merge_apply is called with
    the returned merge_id. The proposal includes the resolved entity
    coreference mapping and a pre-merge snapshot for reversibility.
    """
    kg = _get_kg()
    source = params.get("source_world") or params.get("source")
    target = params.get("target_world") or params.get("target")
    if not source or not target:
        return {"ok": False, "error": "source_world and target_world parameters required"}
    try:
        proposal = kg.propose_merge(source, target, notes=params.get("notes", ""))
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, **proposal}


def _kg_merge_apply_impl(params: dict) -> dict:
    """Execute a pending merge proposal."""
    kg = _get_kg()
    merge_id = params.get("merge_id")
    if not merge_id:
        return {"ok": False, "error": "merge_id parameter required"}
    try:
        result = kg.apply_merge(merge_id)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, **result}


def _kg_merge_reverse_impl(params: dict) -> dict:
    """Reverse a previously-applied merge from its snapshot."""
    kg = _get_kg()
    merge_id = params.get("merge_id")
    if not merge_id:
        return {"ok": False, "error": "merge_id parameter required"}
    try:
        result = kg.reverse_merge(merge_id)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, **result}


# ── Stage 5b approval gate (clm / 21h Phase 1) ──────────────────────


def _kg_merge_approve_impl(params: dict) -> dict:
    """Approve a pending merge candidate so it can be applied.

    Stage 5b approval gate: apply_merge refuses to execute unless the
    candidate file's status is 'approved'. This tool flips that status
    from the gaia-study review surface (or any approver).
    """
    kg = _get_kg()
    merge_id = params.get("merge_id")
    if not merge_id:
        return {"ok": False, "error": "merge_id parameter required"}
    approver = params.get("approver", "architect")
    try:
        candidate = kg.approve_merge(merge_id, approver=approver)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, **candidate}


def _kg_merge_reject_impl(params: dict) -> dict:
    """Reject a pending merge candidate — blocks future apply."""
    kg = _get_kg()
    merge_id = params.get("merge_id")
    if not merge_id:
        return {"ok": False, "error": "merge_id parameter required"}
    reason = params.get("reason", "")
    try:
        candidate = kg.reject_merge(merge_id, reason=reason)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, **candidate}


def _kg_merge_list_pending_impl(params: dict) -> dict:
    """List all candidate files whose status is 'pending'.

    Used by gaia-study's review queue to surface unresolved merges.
    Reads directly from the merge_candidates_dir so it works
    cross-container without requiring SQL access.
    """
    kg = _get_kg()
    pending: list[dict] = []
    candidates_dir = kg.merge_candidates_dir
    try:
        if not candidates_dir.exists():
            return {"ok": True, "pending": [], "count": 0}
        for entry in sorted(candidates_dir.glob("*.json")):
            try:
                import json as _json
                data = _json.loads(entry.read_text())
                if data.get("status") == "pending":
                    pending.append(data)
            except (OSError, _json.JSONDecodeError):
                continue
    except OSError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "pending": pending, "count": len(pending)}


# ── Tabular workspace (GAIA_Project-19g Phase 1) ────────────────────


def _workspace_list_impl(params: dict) -> dict:
    """List all workbooks in the workspace store."""
    try:
        from gaia_common.utils.workspace import list_workbooks
        return {"ok": True, "workbooks": list_workbooks()}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _workspace_create_impl(params: dict) -> dict:
    """Create a new workbook. params: {name, sheet_name?, overwrite?}."""
    try:
        from gaia_common.utils.workspace import create_workbook
        name = params.get("name", "")
        if not name:
            return {"ok": False, "error": "name parameter required"}
        wb = create_workbook(
            name,
            sheet_name=params.get("sheet_name", "main"),
            overwrite=bool(params.get("overwrite", False)),
        )
        return {"ok": True, "name": wb.name, "sheets": list(wb.sheets.keys())}
    except FileExistsError as e:
        return {"ok": False, "error": str(e), "code": "exists"}
    except (ValueError, OSError) as e:
        return {"ok": False, "error": str(e)}


def _workspace_read_impl(params: dict) -> dict:
    """Read rows. params: {name, sheet?, filter?, sort_by?, descending?, limit?}.

    `filter` is a dict (exact-match column→value); pass None to skip.
    """
    try:
        from gaia_common.utils.workspace import read_rows
        name = params.get("name", "")
        if not name:
            return {"ok": False, "error": "name parameter required"}
        rows = read_rows(
            name,
            sheet=params.get("sheet", "main"),
            filter_=params.get("filter"),
            sort_by=params.get("sort_by"),
            descending=bool(params.get("descending", False)),
            limit=params.get("limit"),
        )
        return {"ok": True, "rows": rows, "count": len(rows)}
    except KeyError as e:
        return {"ok": False, "error": str(e), "code": "sheet_not_found"}
    except ValueError as e:
        return {"ok": False, "error": str(e)}


def _workspace_append_row_impl(params: dict) -> dict:
    """Append one row. params: {name, sheet, row}."""
    try:
        from gaia_common.utils.workspace import append_row
        name = params.get("name", "")
        sheet = params.get("sheet", "main")
        row = params.get("row")
        if not name or not isinstance(row, dict):
            return {"ok": False, "error": "name + row (dict) required"}
        idx = append_row(name, sheet, row)
        return {"ok": True, "row_index": idx}
    except (FileNotFoundError, KeyError) as e:
        return {"ok": False, "error": str(e), "code": "not_found"}
    except (ValueError, TypeError, OSError) as e:
        return {"ok": False, "error": str(e)}


def _workspace_write_cell_impl(params: dict) -> dict:
    """Update a single cell. params: {name, sheet, row_index, column, value}."""
    try:
        from gaia_common.utils.workspace import write_cell
        required = ["name", "sheet", "row_index", "column"]
        missing = [k for k in required if k not in params]
        if missing:
            return {"ok": False, "error": f"missing: {missing}"}
        ok = write_cell(
            params["name"], params["sheet"],
            int(params["row_index"]), params["column"],
            params.get("value"),
        )
        if not ok:
            return {"ok": False, "error": "write failed or row out of range"}
        return {"ok": True}
    except (KeyError, ValueError) as e:
        return {"ok": False, "error": str(e)}


def _workspace_create_sheet_impl(params: dict) -> dict:
    """Add a new sheet to an existing workbook. params: {name, sheet_name}."""
    try:
        from gaia_common.utils.workspace import create_sheet
        name = params.get("name", "")
        sheet_name = params.get("sheet_name", "")
        if not name or not sheet_name:
            return {"ok": False, "error": "name + sheet_name required"}
        ok = create_sheet(name, sheet_name)
        if not ok:
            return {"ok": False, "error": "sheet exists or workbook missing",
                    "code": "exists_or_missing"}
        return {"ok": True}
    except (ValueError, OSError) as e:
        return {"ok": False, "error": str(e)}


def _workspace_delete_sheet_impl(params: dict) -> dict:
    """Remove a sheet. params: {name, sheet_name}. Refuses the last sheet."""
    try:
        from gaia_common.utils.workspace import delete_sheet
        name = params.get("name", "")
        sheet_name = params.get("sheet_name", "")
        if not name or not sheet_name:
            return {"ok": False, "error": "name + sheet_name required"}
        ok = delete_sheet(name, sheet_name)
        if not ok:
            return {"ok": False,
                    "error": "sheet not found OR refused (last sheet)",
                    "code": "not_found_or_last"}
        return {"ok": True}
    except OSError as e:
        return {"ok": False, "error": str(e)}


def _workspace_info_impl(params: dict) -> dict:
    """Summary stats for one sheet. params: {name, sheet?}."""
    try:
        from gaia_common.utils.workspace import sheet_info
        name = params.get("name", "")
        if not name:
            return {"ok": False, "error": "name parameter required"}
        info = sheet_info(name, sheet=params.get("sheet", "main"))
        if not info:
            return {"ok": False, "error": "workbook or sheet not found",
                    "code": "not_found"}
        return {"ok": True, **info}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _kg_merge_get_impl(params: dict) -> dict:
    """Look up a merge by id."""
    kg = _get_kg()
    merge_id = params.get("merge_id")
    if not merge_id:
        return {"ok": False, "error": "merge_id parameter required"}
    record = kg.get_merge(merge_id)
    if not record:
        return {"ok": False, "error": f"merge not found: {merge_id!r}"}
    return {"ok": True, **record}


def _kg_merge_list_impl(params: dict) -> dict:
    """List all merge records, optionally filtered by status."""
    kg = _get_kg()
    status = params.get("status")  # None = all
    records = kg.list_merges(status=status)
    return {"ok": True, "merges": records, "count": len(records)}


# ── Lifecycle tools (Stage 6 / azr) ─────────────────────────────────────

def _kg_world_promote_impl(params: dict) -> dict:
    """Promote an ephemeral world to durable. Idempotent on durable worlds."""
    kg = _get_kg()
    world = params.get("world") or params.get("name") or params.get("id")
    if not world:
        return {"ok": False, "error": "world / name / id parameter required"}
    try:
        result = kg.promote_world(world)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, **result}


def _kg_world_gc_impl(params: dict) -> dict:
    """Garbage-collect expired ephemeral worlds.

    force=True sweeps ALL ephemeral worlds regardless of expiry.
    session_id restricts the sweep to that session.
    """
    kg = _get_kg()
    force = bool(params.get("force", False))
    session_id = params.get("session_id")
    return {"ok": True, **kg.gc_ephemeral_worlds(force=force, session_id=session_id)}


# ── MemPalace (structured memory architecture) ────────────────────────────

_palace_instance = None

# Calls that change her memory without being a tool she chooses (8wom): after
# a drill turn, its lookup feedback marked pages confirmed or unhelpful for
# drill questions. Not in the authority inventory; a drill only skips them.
_DRILL_MEMORY_WRITES = frozenset({"palace_lookup_feedback", "palace_dispute_lookup", "palace_record_check"})


def _marks_use(params: dict) -> bool:
    """A recall marks what it found as in use (kept from the sweep), except a
    drill's: the drill gate sets remember=False (8wom: Simon Says recalls kept
    junk entries alive)."""
    return params.get("remember", True) is not False


def _get_palace():
    """Lazy-load the MemPalace singleton."""
    global _palace_instance
    if _palace_instance is not None:
        return _palace_instance
    from gaia_common.utils.mempalace import MemPalace
    conf = Config()
    palace_config = conf.constants.get("MEMPALACE", {})
    _palace_instance = MemPalace(palace_config)
    return _palace_instance


# i4vn live: told "my pronouns are xe/xem", Core sent palace(store,
# topic="Tamsin's pronouns", content="xe/xem") and got "text parameter
# required". Accept the words she reaches for, with the topic kept.
_TEXT_SYNONYMS = ("text", "content", "memory", "note", "fact", "value", "body")


def _store_text(params: dict) -> str:
    text = next((v.strip() for k in _TEXT_SYNONYMS
                 if isinstance(v := (params or {}).get(k), str) and v.strip()), "")
    topic = (params or {}).get("topic") or (params or {}).get("subject") or ""
    if text and isinstance(topic, str) and topic.strip() and topic.strip().lower() not in text.lower():
        text = f"{topic.strip()}: {text}"
    return text


# Memory writes that record who stored them (_stored_by, from _speaker).
_PROVENANCE_WRITES = frozenset({"palace_store", "kg_add", "add_document"})


def _palace_store_impl(params: dict) -> dict:
    """Store a memory in the palace, with who asked for it to be kept."""
    palace = _get_palace()
    text = _store_text(params)
    if not text:
        return {"ok": False, "error": "text parameter required"}
    source = params.get("source", "conversation")
    date_str = params.get("date")
    stored_by = params.get("_stored_by") if isinstance(params.get("_stored_by"), dict) else None
    return palace.store(text, source=source, date_str=date_str, stored_by=stored_by)


# prip live: asked to check her memory palace, Core sent palace(recall,
# topic="Excalibur") and got "query parameter required". Accept the words
# she reaches for.
_QUERY_SYNONYMS = ("query", "topic", "about", "subject", "entity", "q", "text", "search")


def _query_param(params: dict) -> str:
    for key in _QUERY_SYNONYMS:
        val = (params or {}).get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _palace_recall_impl(params: dict) -> dict:
    """Recall memories by text search with KG enrichment. With no query,
    browse the most recent lookups instead of failing."""
    palace = _get_palace()
    query = _query_param(params)
    if not query:
        out = _palace_lookups_impl({**params, "query": ""})
        out["note"] = "No query given; showing what you looked up most recently."
        return out
    top_k = int(params.get("top_k", 5))
    return palace.recall(query, top_k=top_k, include_archive=bool(params.get("include_archive")),
                         include_lookups=params.get("include_lookups", True) is not False,
                         asker=str(params.get("_asker") or ""),
                         asker_operator=bool(params.get("_asker_operator")), include_conversations=True,
                         touch=_marks_use(params))


_FACT_PARAMS = ("fact", "query", "text", "content", "statement", "information", "info", "data", "value", "note")
_ABOUT_TELLER_RE = re.compile(r"\b(?:my|mine|i|i'm|i've|me|our|ours|we)\b", re.IGNORECASE)


def _knowledge_add_impl(params: dict, indexer) -> dict:
    """Add to what she knows: a file to a knowledge base, or a fact she was
    told. The params are the ones she reaches for: knowledge(add, fact=...)
    failed 15 times before it existed. A told fact keeps who said it, when,
    where and why (`_told_by`, set by gaia-core, never by the model), and stays
    "told" until something independent checks it. One about the teller answers
    only the teller."""
    if params.get("file_path"):
        return indexer.instance(params.get("knowledge_base_name") or "system").add_document(params["file_path"])
    fact = next((str(params[k]).strip() for k in _FACT_PARAMS if params.get(k)), "")
    if not fact:
        return {"ok": False, "error": "Nothing to add: give the fact, or a file_path."}
    teller = params.get("_told_by") if isinstance(params.get("_told_by"), dict) else {"who": "someone"}
    lookups = _get_palace().lookups
    ids = lookups.remember(fact, [{"snippet": fact, "title": f"Told by {teller.get('who') or 'someone'}",
                                   "trust_tier": "told", "told_by": teller,
                                   "about_teller": bool(_ABOUT_TELLER_RE.search(fact))}], kind="told")
    if not ids:
        return {"ok": False, "error": "That's too short to keep as a fact."}
    lookups.pin(ids)
    return {"ok": True, "saved": fact, "trust": "told", "id": ids[0]}


def _palace_validate_lookup_impl(params: dict) -> dict:
    """Record that a memory was checked against something other than the source
    that gave it. The evidence is required: a level with nothing behind it
    would be worse than none."""
    rid, evidence = params.get("id"), params.get("evidence")
    if not rid or not evidence:
        return {"ok": False, "error": "id and evidence are required"}
    n = _get_palace().lookups.validate([str(rid)], by=str(params.get("_by") or "GAIA"),
                                       how=str(params.get("how") or ""), evidence=str(evidence))
    return {"ok": bool(n), "validated": n}


def _palace_store_work_impl(params: dict) -> dict:
    """Keep a whole text, already verified by the caller against two sources."""
    name, text = params.get("name"), params.get("text")
    sources = params.get("sources")
    if not name or not text or not isinstance(sources, list) or len(sources) < 2:
        return {"ok": False, "error": "name, text and at least two sources required"}
    rid = _get_palace().works.remember(name, text, sources)
    return {"ok": bool(rid), "id": rid}


def _palace_recall_work_impl(params: dict) -> dict:
    """A work she knows, whole or the part asked for ('first three stanzas of
    The Raven'). `recited` counts the use; `mentioned` also finds a work a
    question only names in passing."""
    from gaia_common.utils.work_memory import excerpt, requested_part
    query = _query_param(params)
    if not query:
        return {"ok": False, "error": "query parameter required"}
    works = _get_palace().works
    rec = works.recall(query) or (works.mentioned(query) if params.get("mentioned") else None)
    if not rec:
        return {"ok": True, "found": False, "query": query}
    if params.get("recited"):
        works.note_recited(rec["id"])
    part = requested_part(query)
    cut = excerpt(rec["text"], part)
    return {
        "ok": True, "found": True, "id": rec["id"], "name": rec["name"],
        "text": cut if cut is not None else rec["text"],
        "part": part if cut is not None else None,
        "sources": rec.get("sources", []), "learned": (rec.get("learned_at") or "")[:10],
    }


def _palace_store_lookup_impl(params: dict) -> dict:
    """Remember a lookup's results (verbatim + provenance). web_search and
    web_fetch already do this automatically; this is for other callers."""
    results = params.get("results")
    if not isinstance(results, list):
        return {"ok": False, "error": "results (list of {title, url, snippet, ...}) required"}
    ids = _get_palace().lookups.remember(
        params.get("query", ""), results, kind=params.get("kind", "search"))
    return {"ok": True, "ids": ids}


def _palace_recall_lookup_impl(params: dict) -> dict:
    """Recall remembered lookups relevant to a query, best first."""
    query = params.get("query", "")
    if not query:
        return {"ok": False, "error": "query parameter required"}
    hits = _get_palace().lookups.recall(
        query,
        top_k=int(params.get("top_k", 3)),
        min_score=float(params.get("min_score", 0.34)),
        asker=str(params.get("_asker") or ""),
        # 6afh: the archive is searched only when asked ("rummage deeper").
        include_archive=bool(params.get("include_archive")),
        touch=_marks_use(params),
    )
    return {"ok": True, "query": query, "results": hits}


def _palace_dispute_lookup_impl(params: dict) -> dict:
    """Mark remembered lookups as needing revalidation."""
    ids = params.get("ids") or []
    if not isinstance(ids, list):
        return {"ok": False, "error": "ids must be a list"}
    return {"ok": True, "marked": _get_palace().lookups.mark_disputed(ids)}


def _palace_lookup_feedback_impl(params: dict) -> dict:
    """6afh: tell lookup memory whether an answer grounded on these sources
    actually came from them. sources: [{memory_id?, url, snippet}]."""
    question = params.get("question", "")
    sources = params.get("sources")
    if not question or not isinstance(sources, list):
        return {"ok": False, "error": "question and sources (list) required"}
    result = _get_palace().lookups.feedback(question, params.get("answer", ""), sources)
    return {"ok": True, **result}


def _palace_pin_impl(params: dict) -> dict:
    """Keep memories forever (pinned=False releases them). `ids` are lookup
    record ids; `palace_id` is an AAAK wing memory."""
    pinned = params.get("pinned", True) is not False
    palace = _get_palace()
    out: dict = {"ok": True}
    ids = params.get("ids") or []
    if not isinstance(ids, list):
        return {"ok": False, "error": "ids must be a list"}
    if ids:
        out["lookups"] = palace.lookups.pin(ids, pinned=pinned)
    if params.get("palace_id"):
        out["palace"] = palace.pin(str(params["palace_id"]), pinned=pinned)
    if not ids and not params.get("palace_id"):
        return {"ok": False, "error": "ids (lookups) or palace_id required"}
    return out


def _palace_restore_impl(params: dict) -> dict:
    """Bring archived memories back into everyday recall."""
    palace = _get_palace()
    ids = params.get("ids") or []
    if not isinstance(ids, list):
        return {"ok": False, "error": "ids must be a list"}
    out: dict = {"ok": True, "lookups": palace.lookups.restore(ids) if ids else 0}
    if params.get("palace_id"):
        out["palace"] = palace.restore(str(params["palace_id"]))
    return out


def _palace_lifecycle_sweep_impl(params: dict) -> dict:
    """Archive idle / unused / long-stale memories (pinned and permanent
    ones are never moved). dry_run=True reports without moving."""
    return _get_palace().sweep(dry_run=bool(params.get("dry_run")))


def _palace_lookups_impl(params: dict) -> dict:
    """prip: what GAIA has looked up before, as she reads it — the fact, its
    source and date, and flags (stale, disputed, archived, answered_well).
    With a query: the most relevant lookups. Without: the most recently
    used, for browsing. archive=True also searches the archive."""
    from gaia_common.utils.lookup_memory import compact_lookup
    lookups = _get_palace().lookups
    try:
        top_k = max(1, min(int(params.get("top_k", 5)), 20))
    except (TypeError, ValueError):
        top_k = 5
    include_archive = bool(params.get("archive") or params.get("include_archive"))
    asker = str(params.get("_asker") or "")
    query = _query_param(params)
    if query:
        hits = lookups.recall(query, top_k=top_k, include_archive=include_archive, asker=asker,
                              touch=_marks_use(params))
    else:
        hits = lookups.recent(limit=top_k, include_archive=include_archive, asker=asker)
    results = [compact_lookup(h) for h in hits]
    out: dict = {"ok": True, "query": query, "results": results}
    if not results:
        out["note"] = ("Nothing remembered about that." if not include_archive
                       else "Nothing remembered about that, archive included.")
    return out


# Searches the background re-check leaves for her conversations.
REVALIDATE_SEARCH_RESERVE = 20


def _palace_lookup_revalidate_impl(params: dict) -> dict:
    """prip: re-check stale or disputed lookups she actually uses, one web
    search each (its results are remembered as usual, which refreshes a
    record the web still returns). Stops while REVALIDATE_SEARCH_RESERVE
    searches remain in the hourly budget, so it never starves conversation."""
    from gaia_mcp import web_tools
    lookups = _get_palace().lookups
    try:
        limit = max(1, min(int(params.get("limit", 5)), 20))
    except (TypeError, ValueError):
        limit = 5
    candidates = lookups.revalidation_candidates(limit=limit)
    checked, refreshed, skipped = [], [], []
    for cand in candidates:
        try:
            _trust, search_limiter, _fetch = web_tools._get_config()
            if search_limiter.remaining <= REVALIDATE_SEARCH_RESERVE:
                skipped.append(cand["id"])
                continue
            res = web_tools.web_search({"query": cand["query"], "max_results": 5})
        except Exception as e:
            logger.warning("Lookup re-check for %s (%r) failed: %s", cand["id"], cand["query"][:80], e)
            continue
        checked.append(cand["id"])
        if any(r.get("memory_id") == cand["id"] for r in (res or {}).get("results", [])):
            refreshed.append(cand["id"])
    lookups.note_recheck(checked)
    logger.info("Lookup re-check: %d candidate(s), %d searched, %d still on the web (refreshed), "
                "%d deferred for the search budget", len(candidates), len(checked), len(refreshed), len(skipped))
    return {"ok": True, "candidates": len(candidates), "checked": checked,
            "refreshed": refreshed, "deferred": skipped}


def _palace_navigate_impl(params: dict) -> dict:
    """Browse the palace spatially. Restricted wings and rooms stay shut:
    this is the requested path, so include_restricted is never taken from
    the call (zbwe)."""
    palace = _get_palace()
    wing = params.get("wing") or params.get("location") or params.get("name")
    room = params.get("room") or params.get("section") or params.get("shelf")
    if isinstance(wing, str) and "/" in wing and not room:
        wing, room = wing.split("/", 1)
    return palace.navigate(wing=wing, room=room)


def _palace_read_impl(params: dict) -> dict:
    """Read a library document (blueprint, tool page, contract, core
    document), in parts. Never opens a restricted shelf (zbwe)."""
    # 9yd2: she asks for doc_id ("Continuity" read as "no such document")
    doc = next((str(params[k]) for k in ("doc", "doc_id", "id", "doc_name", "document", "name", "file",
                                           "title", "filename", "query")
                if str(params.get(k) or "").strip()), "")
    wing = params.get("wing")
    room = params.get("room") or params.get("section") or params.get("shelf")
    if isinstance(wing, str) and "/" in wing and not room:
        wing, room = wing.split("/", 1)
    try:
        part = int(params.get("part") or params.get("page") or 1)
    except (TypeError, ValueError):
        part = 1
    return _get_palace().read(doc=doc, wing=wing, room=room, part=part)


def _palace_search_impl(params: dict) -> dict:
    """palace(recall) as she asks it: memories, lookups, works, what was said,
    and the library shelves. Restricted rooms are left out (zbwe)."""
    query = _query_param(params)
    if not query:
        return _palace_recall_impl(params)
    return _get_palace().recall(query, top_k=int(params.get("top_k", 5)),
                                include_archive=bool(params.get("include_archive")),
                                include_lookups=params.get("include_lookups", True) is not False,
                                asker=str(params.get("_asker") or ""),
                                asker_operator=bool(params.get("_asker_operator")),
                                include_conversations=True, include_library=True,
                                touch=_marks_use(params))


def _sketch(action: str, p: dict) -> dict:
    """sketch(draw/list/show): her pictures (tl1p.2)."""
    from gaia_mcp import sketch_tools as st
    if action == "face":
        from gaia_common.utils.domain_tools import speaker_kind
        return st.sketch_face(p, chooser=speaker_kind(_CALL_SPEAKER.get()))
    return {"draw": st.sketch_draw, "list": st.sketch_list, "show": st.sketch_show}[action](p)


def _samvega(action: str, p: dict) -> dict:
    """samvega(list/show/note/status): her findings as a tracker (aidw.5)."""
    from gaia_common.utils import samvega_ledger as ledger
    ref = str(p.get("id") or p.get("finding_id") or p.get("finding") or p.get("ref") or "").strip()
    # The verb she used is the move she meant: samvega(investigate, ...) live
    # 2026-11-22; and a note carrying a status is a status change.
    verb = str(p.get("_verb") or p.get("action") or "").lower()
    moves = {"investigate": "investigating", "dismiss": "dismissed", "fix": "fixed", "resolve": "fixed",
             "close": "fixed", "reopen": "open"}
    if verb in moves and not p.get("status"):
        p = {**p, "status": moves[verb]}
        action = "status"
    if action == "note" and p.get("status") and not (p.get("text") or p.get("note")):
        action = "status"
    if action == "list":
        try:
            limit = max(1, min(int(p.get("limit") or 10), 50))
        except (TypeError, ValueError):
            limit = 10
        return ledger.list_findings(status=str(p.get("status") or "active").lower(), limit=limit)
    if action == "show":
        return ledger.show(ref)
    if action == "note":
        return ledger.note(ref, str(p.get("text") or p.get("note") or ""), by="GAIA")
    return ledger.set_status(ref, str(p.get("status") or ""), reason=str(p.get("reason") or p.get("note") or ""),
                             by="GAIA", as_code=False)


def _palace_status_impl(params: dict) -> dict:
    """Get palace-wide stats."""
    palace = _get_palace()
    return palace.status()


def _list_knowledge_bases_impl(params: dict) -> dict:
    """Return all configured knowledge bases and their doc directories."""
    conf = Config()
    kbs = conf.constants.get("KNOWLEDGE_BASES", {})
    return {
        "ok": True,
        "knowledge_bases": {
            name: {"doc_dir": cfg.get("doc_dir"), "description": cfg.get("description", "")}
            for name, cfg in kbs.items()
        }
    }

def _list_tree_impl(params: dict):
    """Produce a bounded directory tree with depth/entry limits."""
    root = params.get("path") or "/knowledge"
    max_depth = int(params.get("max_depth", 3))
    max_entries = int(params.get("max_entries", 200))
    max_depth = max(1, min(max_depth, 6))
    max_entries = max(10, min(max_entries, 1000))

    root_path = Path(root).resolve()
    if not _listable(root_path):
        raise ValueError(f"Path not allowed: {root_path}. Allowed: {', '.join(_LIST_ROOTS)}")
    if not root_path.exists() or not root_path.is_dir():
        raise ValueError(f"{root_path} is not a directory")

    lines = []
    count = 0

    def add_line(depth, name):
        nonlocal count
        if count >= max_entries:
            return False
        indent = "    " * depth
        lines.append(f"{indent}{name}")
        count += 1
        return True

    def walk(path: Path, depth: int):
        if depth > max_depth:
            return
        entries = sorted(path.iterdir(), key=lambda x: x.name)
        for entry in entries:
            if count >= max_entries:
                return
            # Skip noisy/hidden folders and bulky archives
            if _skipped(entry.name) or entry.name == "archive":
                continue
            name = entry.name + ("/" if entry.is_dir() else "")
            if not add_line(depth, name):
                return
            if entry.is_dir():
                walk(entry, depth + 1)

    add_line(0, str(root_path))
    walk(root_path, 1)
    truncated = count >= max_entries
    return {"ok": True, "path": str(root_path), "max_depth": max_depth, "max_entries": max_entries, "truncated": truncated, "tree": "\n".join(lines)}


def _read_file_impl(params: dict):
    """Read a file with an allowlist and size guard."""
    path = params.get("path")
    if not path:
        raise ValueError("path is required")
    p = Path(path).resolve()
    if not _listable(p):
        raise ValueError(f"Path not allowed: {p}. Allowed: {', '.join(_LIST_ROOTS)}")
    if _secret_shaped(p):
        raise ValueError(f"{p.name} holds secrets and isn't readable")
    _why = _read_scope_refusal(p)
    if _why:
        from gaia_common.utils.flag_defaults import read_file_scope_mode
        _sp = _CALL_SPEAKER.get() or {}
        _who = _sp.get("who") or _sp.get("id") or ("operator" if _sp.get("operator") else "") or "no speaker"
        if read_file_scope_mode() == "enforce":
            logger.warning("read_file refused %s (%s) caller=%s route=read_file", p, _why, _who)
            raise ValueError(f"{p} isn't readable with read_file ({_why})")
        logger.warning("harden-log: read_file would refuse %s (%s) caller=%s route=read_file", p, _why, _who)
    if not p.is_file():
        raise ValueError(f"{p} is not a file")
    data = p.read_bytes()
    max_bytes = 512 * 1024
    if len(data) > max_bytes:
        raise ValueError(f"File too large to read safely ({len(data)} bytes > {max_bytes})")
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception:
        text = data.decode("latin-1", errors="replace")
    return {"ok": True, "path": str(p), "bytes": len(data), "content": text}


# VECTOR_INDEX_PATH (from mcp_lite_server.py) is missing here. It was a global constant.
# Need to decide how to provide it. Perhaps through config.
VECTOR_INDEX_PATH = Path("./knowledge/vector_store/index.json") # Placeholder for now.


def _count_chars_impl(params: dict):
    """Count character occurrences — compensates for tokenization blindness."""
    text = params.get("text", "")
    char = params.get("char", "")
    if not text or not char:
        return {"error": "text and char required"}
    char = char[0].lower()  # Single character
    count = text.lower().count(char)
    positions = [i + 1 for i, c in enumerate(text.lower()) if c == char]
    return {
        "text": text,
        "char": char,
        "count": count,
        "positions": positions,
        "spelled_out": "-".join(text.lower()),
    }


def _recall_events_impl(params: dict):
    """Recall recent system events from episodic memory."""
    try:
        from gaia_common.event_buffer import EventBuffer
        buf = EventBuffer.instance()

        hours = float(params.get("hours", 6))
        limit = int(params.get("limit", 20))
        use_cfr = bool(params.get("cfr", False))

        if use_cfr:
            # Full detailed log for CFR analysis
            text = buf.full_formatted(hours=hours)
            events = buf.full(hours=hours)
            return {
                "ok": True,
                "mode": "cfr",
                "scope": "system-wide: events from every conversation and service, not only this one",
                "hours": hours,
                "event_count": len(events),
                "timeline": text,
            }
        else:
            # Concise recent summary
            events = buf.recent(n=limit)
            text = buf.recent_formatted(n=limit)
            return {
                "ok": True,
                "mode": "recent",
                "event_count": len(events),
                # la6r: read as this conversation's past, these became
                # "earlier today you asked about public transit".
                "scope": "system-wide: events from every conversation and service, not only this one",
                "timeline": text,
            }
    except ImportError:
        return {"ok": False, "error": "Event buffer not available"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _memory_status_impl(params: dict):
    """Summarize vector index status."""
    VECTOR_INDEX_PATH = Path("/knowledge/vector_store/index.json")
    vi = VectorIndexer.instance()
    vi.refresh_index()
    docs = vi.index.get("docs") or []
    embeddings = vi.index.get("embeddings") or []
    return {
        "ok": True,
        "doc_count": len(docs),
        "embedding_count": len(embeddings),
        "index_path": str(VECTOR_INDEX_PATH), # Uses VECTOR_INDEX_PATH
        "model_path": vi.model_path,
    }

def _memory_query_impl(params: dict):
    query = params.get("query")
    top_k = int(params.get("top_k", 5))
    if not query:
        raise ValueError("query is required")
    vi = VectorIndexer.instance()
    results = vi.query(query, top_k=top_k)
    return {"ok": True, "results": results}

def _memory_rebuild_index_impl(params: dict):
    doc_dir = params.get("doc_dir") or "./knowledge/system_reference/GAIA_Function_Map"
    Path("/knowledge/vector_store/index.json") # Define here for now
    vi = VectorIndexer.instance()
    ok = vi.build_index_from_docs()
    vi.refresh_index()
    return {
        "ok": bool(ok),
        "doc_count": len(vi.index.get("docs") or []),
        "model_path": vi.model_path,
        "indexed_dir": str(Path(doc_dir).resolve()),
    }


def _find_files_impl(params: dict):
    """Search for files by substring under an allowlisted root, bounded by depth and result count."""
    query = (params.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    # "path" too: that's what she passes (om8n live test). Her repo by default.
    root = Path(params.get("root") or params.get("path") or _REPO).resolve()
    max_depth = int(params.get("max_depth", 5))
    max_results = int(params.get("max_results", 50))
    max_depth = max(1, min(max_depth, 8))
    max_results = max(1, min(max_results, 200))

    if not _listable(root):
        raise ValueError(f"Root not allowed: '{root}'. find_files is restricted to: {', '.join(_LIST_ROOTS)}")
    if not root.exists() or not root.is_dir():
        raise ValueError(f"{root} is not a directory")

    results: List[str] = []
    def walk(path: Path, depth: int):
        if depth > max_depth or len(results) >= max_results:
            return
        try:
            entries = sorted(path.iterdir(), key=lambda x: x.name)
        except Exception:
            return
        for entry in entries:
            if len(results) >= max_results:
                return
            try:
                if _skipped(entry.name):
                    continue
                if entry.is_file() and query.lower() in entry.name.lower():
                    results.append(str(entry.resolve()))
                if entry.is_dir():
                    walk(entry, depth + 1)
            except Exception:
                continue
    walk(root, 0)
    out = {"ok": True, "query": query, "root": str(root), "max_depth": max_depth, "results": results,
           "truncated": len(results) >= max_results}
    if not results:
        # Say where it looked: "no matches" read as "I don't have those files".
        out["note"] = (f"No file names containing '{query}' under {root} (to depth {max_depth}). "
                       f"Other places to search: {', '.join(r for r in _LIST_ROOTS if r != str(root))}.")
    return out


def _find_relevant_documents(params: dict):
    """Find documents relevant to a query within a knowledge base."""
    query = params.get("query")
    knowledge_base_name = params.get("knowledge_base_name")
    
    if not query or not knowledge_base_name:
        raise ValueError("query and knowledge_base_name are required")

    # FIX: Use Config directly instead of the missing load_knowledge_bases import
    conf = Config() # Instantiate Config here
    
    # Access the KNOWLEDGE_BASES dictionary from constants
    knowledge_bases = conf.constants.get("KNOWLEDGE_BASES", {})
    kb_config = knowledge_bases.get(knowledge_base_name)

    if not kb_config:
        # Fallback: check if the user passed a direct path or if it's in a different config structure
        available = list(knowledge_bases.keys())
        logger.warning(f"Knowledge base '{knowledge_base_name}' not found. Available: {available}")
        return {
            "files": [],
            "error": f"Knowledge base '{knowledge_base_name}' not found.",
            "available_knowledge_bases": available  # ← tell the model what exists
        }

    doc_dir = kb_config.get("doc_dir")
    
    # Safety Check: Ensure directory exists
    if not os.path.exists(doc_dir):
        logger.warning(f"Doc directory not found: {doc_dir}") 
        return {"files": []}

    # Prepare grep command
    keywords = query.split()
    safe_keywords = [k for k in keywords if k.isalnum()] 
    
    if not safe_keywords:
        return {"files": []}

    # Construct grep command: grep -r -i -l -E "term1|term2" /path/to/docs
    pattern = "|".join(safe_keywords)
    cmd = ["grep", "-r", "-i", "-l", "-E", pattern, doc_dir]

    try:
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            check=True
        )
        files = result.stdout.strip().splitlines()
        return {"files": files}

    except subprocess.CalledProcessError as e:
        # Grep returns exit code 1 if NO matches are found.
        if e.returncode == 1:
            return {"files": []}
        
        logger.error(f"Grep failed with error: {e.stderr}")
        raise RuntimeError(f"Search command failed: {e.stderr}")


# --- Response Fragmentation Tools ---

def _fragment_write_impl(params: dict) -> dict:
    """Store a response fragment for later assembly."""
    parent_request_id = params.get("parent_request_id")
    if not parent_request_id:
        raise ValueError("parent_request_id is required")

    sequence = int(params.get("sequence", 0))
    content = params.get("content", "")
    continuation_hint = params.get("continuation_hint", "")
    is_complete = bool(params.get("is_complete", False))
    token_count = int(params.get("token_count", 0))

    return _gaia_helper.fragment_write(
        parent_request_id=parent_request_id,
        sequence=sequence,
        content=content,
        continuation_hint=continuation_hint,
        is_complete=is_complete,
        token_count=token_count
    )


def _fragment_read_impl(params: dict) -> dict:
    """Retrieve all fragments for a given request."""
    parent_request_id = params.get("parent_request_id")
    if not parent_request_id:
        raise ValueError("parent_request_id is required")

    fragments = _gaia_helper.fragment_read(parent_request_id)
    return {"ok": True, "fragments": fragments, "count": len(fragments)}


def _fragment_assemble_impl(params: dict) -> dict:
    """Assemble fragments into a complete response."""
    parent_request_id = params.get("parent_request_id")
    if not parent_request_id:
        raise ValueError("parent_request_id is required")

    seam_overlap_check = bool(params.get("seam_overlap_check", True))
    return _gaia_helper.fragment_assemble(parent_request_id, seam_overlap_check=seam_overlap_check)


def _fragment_list_pending_impl(params: dict) -> dict:
    """List all pending (incomplete) fragment requests."""
    pending = _gaia_helper.fragment_list_pending()
    return {"ok": True, "pending": pending, "count": len(pending)}


def _fragment_clear_impl(params: dict) -> dict:
    """Clear fragments for a specific request or all fragments."""
    parent_request_id = params.get("parent_request_id")  # Optional
    result = _gaia_helper.fragment_clear(parent_request_id)
    return {"ok": True, "message": result}


# --- Study Mode / LoRA Adapter Tools (Gateway to gaia-study service) ---

_study_client = None


def _get_study_client():
    """Get the study service client (gateway to gaia-study)."""
    global _study_client
    if _study_client is None:
        _study_client = get_study_client()
    return _study_client


async def _study_start_impl(params: dict) -> dict:
    """Start a study session to learn from documents (via gaia-study gateway)."""
    adapter_name = params.get("adapter_name")
    documents = params.get("documents", [])

    if not adapter_name:
        raise ValueError("adapter_name is required")
    if not documents:
        raise ValueError("documents list is required and cannot be empty")

    client = _get_study_client()
    try:
        return await client.post("/study/start", {
            "adapter_name": adapter_name,
            "documents": documents,
            "tier": int(params.get("tier", 3)),
            "pillar": params.get("pillar", "general"),
            "description": params.get("description", ""),
            "max_steps": int(params.get("max_steps", 100)),
            "activation_triggers": params.get("activation_triggers", []),
            "tags": params.get("tags", []),
        })
    except Exception as e:
        logger.error(f"Failed to start study via gateway: {e}")
        return {"ok": False, "error": str(e), "errorCategory": "network", "isRetryable": True}


async def _study_status_impl(params: dict) -> dict:
    """Get current study mode status (via gaia-study gateway)."""
    client = _get_study_client()
    try:
        return await client.get("/study/status")
    except Exception as e:
        logger.error(f"Failed to get study status via gateway: {e}")
        return {"state": "error", "message": str(e)}


async def _study_cancel_impl(params: dict) -> dict:
    """Cancel an in-progress training session (via gaia-study gateway)."""
    client = _get_study_client()
    try:
        return await client.post("/study/cancel")
    except Exception as e:
        logger.error(f"Failed to cancel study via gateway: {e}")
        return {"ok": False, "message": str(e)}


async def _adapter_list_impl(params: dict) -> dict:
    """List available LoRA adapters (via gaia-study gateway)."""
    client = _get_study_client()
    tier = params.get("tier")
    try:
        query_params = {"tier": tier} if tier is not None else None
        return await client.get("/adapters", params=query_params)
    except Exception as e:
        logger.error(f"Failed to list adapters via gateway: {e}")
        return {"ok": False, "adapters": [], "error": str(e), "errorCategory": "network", "isRetryable": True}


async def _adapter_load_impl(params: dict) -> dict:
    """Load a LoRA adapter for use in generation (via gaia-study gateway)."""
    adapter_name = params.get("adapter_name")
    tier = int(params.get("tier", 3))

    if not adapter_name:
        raise ValueError("adapter_name is required")

    client = _get_study_client()
    try:
        return await client.post("/adapters/load", {
            "adapter_name": adapter_name,
            "tier": tier
        })
    except Exception as e:
        logger.error(f"Failed to load adapter via gateway: {e}")
        return {"ok": False, "error": str(e), "errorCategory": "network", "isRetryable": True}


async def _adapter_unload_impl(params: dict) -> dict:
    """Unload a LoRA adapter (via gaia-study gateway)."""
    adapter_name = params.get("adapter_name")

    if not adapter_name:
        raise ValueError("adapter_name is required")

    client = _get_study_client()
    try:
        return await client.post("/adapters/unload", {
            "adapter_name": adapter_name,
            "tier": int(params.get("tier", 3))
        })
    except Exception as e:
        logger.error(f"Failed to unload adapter via gateway: {e}")
        return {"ok": False, "error": str(e), "errorCategory": "network", "isRetryable": True}


async def _adapter_delete_impl(params: dict) -> dict:
    """Delete a LoRA adapter (via gaia-study gateway)."""
    adapter_name = params.get("adapter_name")
    tier = int(params.get("tier", 3))

    if not adapter_name:
        raise ValueError("adapter_name is required")

    client = _get_study_client()
    try:
        return await client.delete(f"/adapters/{adapter_name}", params={"tier": tier})
    except Exception as e:
        logger.error(f"Failed to delete adapter via gateway: {e}")
        return {"ok": False, "error": str(e), "errorCategory": "network", "isRetryable": True}


async def _adapter_info_impl(params: dict) -> dict:
    """Get detailed info about a specific adapter (via gaia-study gateway)."""
    adapter_name = params.get("adapter_name")
    tier = int(params.get("tier", 3))

    if not adapter_name:
        raise ValueError("adapter_name is required")

    client = _get_study_client()
    try:
        return await client.get(f"/adapters/{adapter_name}", params={"tier": tier})
    except Exception as e:
        logger.error(f"Failed to get adapter info via gateway: {e}")
        return {"ok": False, "error": str(e), "errorCategory": "network", "isRetryable": True}


# ── Self-Introspection Tools ────────────────────────────────────────────────

# Map service names to their log file paths inside the container
_LOG_FILE_MAP = {
    "gaia-core": "/logs/gaia-core.log",
    "gaia-web": "/logs/gaia-web.log",
    "gaia-mcp": "/logs/gaia-mcp.log",
    "gaia-study": "/logs/gaia-study.log",
    "discord": "/logs/discord_bot.log",
}

# ---------------------------------------------------------------------------
# CFR Conversation Review — ingest conversation history for deep review
# ---------------------------------------------------------------------------

def _cfr_review_conversation(params: dict) -> dict:
    """Export current session's conversation history to a temp file and CFR-ingest it.

    This allows GAIA to use CFR focus/compress/synthesize on her own conversation
    history — reviewing earlier exchanges at variable resolution.

    Params:
        session_id (str, optional): Session to review. Fetched from gaia-core.

    Returns:
        CFR ingest result with doc_id and section count.
    """
    import json as _json
    import tempfile
    from urllib.request import Request, urlopen

    session_id = params.get("session_id", "")

    # Step 1: Fetch conversation history from gaia-core
    try:
        core_url = os.environ.get("GAIA_CORE_ENDPOINT", "http://gaia-core:6415")

        # If no session_id, get the most recent active session
        # gaia-core serves /api/sessions (newest first); the old /session/list
        # and /session/{id}/history paths 404'd every time (rdq1.5). Sessions
        # no person is in (drills, probes) are skipped.
        if not session_id:
            from gaia_common.utils.drill import is_machine_session
            req = Request(f"{core_url}/api/sessions", method="GET")
            with urlopen(req, timeout=10) as resp:
                listing = _json.loads(resp.read())
            for s in listing.get("sessions", []) if isinstance(listing, dict) else []:
                sid = s.get("session_id", "")
                if sid and not is_machine_session(sid):
                    session_id = sid
                    break

        if not session_id:
            return {"ok": False, "error": "No active session found"}

        # Fetch history for this session
        from urllib.parse import quote
        req = Request(f"{core_url}/api/sessions/{quote(session_id, safe='')}/history", method="GET")
        with urlopen(req, timeout=10) as resp:
            history = _json.loads(resp.read()).get("messages", [])

        if not history:
            return {"ok": False, "error": f"No history for session {session_id}"}

    except Exception as e:
        # Fallback: try reading from the markdown chat log directly
        log_path = f"/logs/chat_history/{session_id}.md"
        if os.path.exists(log_path):
            with open(log_path) as f:
                history_text = f.read()
            if history_text.strip():
                # Write directly and ingest
                tmp = tempfile.NamedTemporaryFile(
                    mode="w", suffix=".md", prefix=f"conv_{session_id}_",
                    dir="/shared/gaia_state/cfr", delete=False,
                )
                tmp.write(history_text)
                tmp.close()

                doc_id = f"conversation_{session_id[:16]}"
                result = _cfr_manager.ingest(file_path=tmp.name, doc_id=doc_id)
                result["session_id"] = session_id
                result["source"] = "chat_log_file"
                return result

        return {"ok": False, "error": f"Could not fetch session history: {e}"}

    # Step 2: Format history as readable markdown
    lines = [f"# Conversation History: {session_id}\n"]
    for msg in history:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        ts = msg.get("timestamp", "")
        lines.append(f"### {role}" + (f" ({ts})" if ts else ""))
        lines.append(content)
        lines.append("")

    history_text = "\n".join(lines)

    # Step 3: Write to temp file
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", prefix=f"conv_{session_id[:16]}_",
        dir="/shared/gaia_state/cfr", delete=False,
    )
    tmp.write(history_text)
    tmp.close()

    # Step 4: CFR ingest
    doc_id = f"conversation_{session_id[:16]}"
    result = _cfr_manager.ingest(file_path=tmp.name, doc_id=doc_id)
    result["session_id"] = session_id
    result["source"] = "session_manager"
    result["message_count"] = len(history)

    logger.info("CFR conversation review: session=%s, %d messages, %d sections",
                session_id, len(history), result.get("section_count", 0))

    return result


# Severity levels in ascending order
_LEVEL_ORDER = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}


def _issue_ledger():
    from gaia_common.utils import issue_ledger
    return issue_ledger


def _introspect_turns_impl(params: dict) -> dict:
    """a0aw.6: her turns over a time window, one block per turn (Notice step)."""
    from gaia_common.utils import turn_review
    from gaia_common.utils.domain_tools import speaker_kind
    # The log holds every conversation: she reviews it with Azrael or on her own.
    if speaker_kind(_CALL_SPEAKER.get()) == "person":
        return {"ok": True, "turns": 0,
                "text": "My turn log holds other people's conversations too, so I only go over it "
                        "with Azrael or on my own. What you've said to me is in this conversation."}
    # The selector sees action names, not params, so asks like "the last three hours"
    # arrive without a window: default to a day and let the budget keep the newest.
    hours = params.get("hours")
    since = turn_review.parse_window_bound(
        params.get("since") or params.get("start_time")
        or (float(hours) * 60 if str(hours or "").replace(".", "", 1).isdigit() else 24 * 60))
    until = turn_review.parse_window_bound(params.get("until") or params.get("end_time"))
    result = turn_review.review_turns(
        Path(_LOG_FILE_MAP["gaia-core"]), Path(os.environ.get("GAIA_CHAT_HISTORY_DIR", "/logs/chat_history")),
        since=since, until=until, limit=int(params.get("limit") or 12),
        search=str(params.get("search") or ""), session=str(params.get("session") or ""),
        include_reviews=bool(params.get("include_reviews")),
        skills_dir=Path(os.environ.get("GAIA_SKILLS_DIR", "/knowledge/skills")))
    raw = result.pop("_raw_lines", [])
    _issue_ledger().record_shown(result["text"].splitlines() + raw)
    return result


def _introspect_logs_impl(params: dict) -> dict:
    """View recent service logs for self-diagnosis."""
    service = params.get("service")
    if not service:
        raise ValueError("service is required")

    lines_requested = min(int(params.get("lines", 50)), 200)
    search = (params.get("search") or "").strip().lower()
    level = (params.get("level") or "").strip().upper()

    log_path = _LOG_FILE_MAP.get(service)
    if not log_path:
        return {"ok": False, "error": f"Unknown service: {service}. Valid: {list(_LOG_FILE_MAP.keys())}"}

    p = Path(log_path)
    if not p.is_file():
        return {"ok": False, "error": f"Log file not found: {log_path}. Service may not have started yet or logging is not configured."}

    # Read efficiently: for files > 2MB, only read the tail
    max_read = 2 * 1024 * 1024  # 2MB
    file_size = p.stat().st_size

    try:
        if file_size > max_read:
            with open(p, "rb") as f:
                f.seek(-max_read, 2)
                raw = f.read().decode("utf-8", errors="replace")
            # Drop the first (likely partial) line
            all_lines = raw.split("\n")[1:]
        else:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.read().split("\n")
    except Exception as e:
        return {"ok": False, "error": f"Failed to read log file: {e}", "errorCategory": "resource", "isRetryable": True}

    # Remove trailing empty line from split
    if all_lines and all_lines[-1] == "":
        all_lines = all_lines[:-1]

    total_in_file = len(all_lines)

    # Apply severity filter
    if level and level in _LEVEL_ORDER:
        min_level = _LEVEL_ORDER[level]
        filtered = []
        for line in all_lines:
            for lv, lv_num in _LEVEL_ORDER.items():
                if lv_num >= min_level and (f" {lv}:" in line or f" {lv} " in line):
                    filtered.append(line)
                    break
        all_lines = filtered

    # Apply search filter
    if search:
        all_lines = [line for line in all_lines if search in line.lower()]

    # a0aw.6: honour a time window (she asked with start_time; it was ignored and
    # she got the tail, i.e. her own turn). Minutes back or ISO; untimed lines drop.
    from gaia_common.utils import turn_review
    since = turn_review.parse_window_bound(params.get("since") or params.get("start_time"))
    until = turn_review.parse_window_bound(params.get("until") or params.get("end_time"))
    if since or until:
        windowed = []
        for line in all_lines:
            m = turn_review.LOG_LINE.match(line[:400])
            ts = turn_review._ts(m.group(1)) if m else None
            if ts and (not since or ts >= since) and (not until or ts <= until):
                windowed.append(line)
        all_lines = windowed

    # Take the last N lines; a line can hold a whole packet, so cap each
    result_lines = [ln if len(ln) <= 500 else ln[:500] + " …" for ln in all_lines[-lines_requested:]]
    _issue_ledger().record_shown(result_lines)

    return {
        "ok": True,
        "service": service,
        "log_file": log_path,
        "file_size_bytes": file_size,
        "total_lines_in_file": total_in_file,
        "lines_after_filter": len(all_lines),
        "lines_returned": len(result_lines),
        "content": "\n".join(result_lines),
    }


# ── Promotion & Blueprint Tools ─────────────────────────────────────────────


def _generate_blueprint_impl(params: Dict) -> Dict:
    """A service's blueprint: the generated page (routes, calls, ports, env,
    volumes, secrets, health) plus its role and purpose. Blueprints are
    generated from the code and compose (rdq1, 2026-12-01); this used to
    draft a new hand-kept YAML, which nothing read back."""
    service_id = (params.get("service_id") or "").strip()
    if not service_id:
        raise ValueError("service_id is required")
    from gaia_common.utils.blueprint_io import load_blueprint, _blueprints_root
    bp = load_blueprint(service_id)
    if bp is None:
        return {"ok": False, "error": f"No service called {service_id} in the generated inventory"}
    page = _blueprints_root() / "generated" / f"{service_id}.md"
    try:
        text = page.read_text(encoding="utf-8")
    except OSError:
        text = ""
    return {
        "ok": True,
        "service_id": service_id,
        "role": bp.role,
        "purpose": bp.intent.purpose if bp.intent else "",
        "inbound": len(bp.inbound_interfaces()),
        "outbound": len(bp.outbound_interfaces()),
        "depends_on": [d.id for d in bp.dependencies.services],
        "path": str(page),
        "page": text[:12000],
    }

def _assess_promotion_impl(params: Dict) -> Dict:
    """Run promotion readiness assessment for a candidate service."""
    service_id = params.get("service_id")
    if not service_id:
        raise ValueError("service_id is required")

    try:
        from gaia_common.utils.promotion_readiness import assess_promotion_readiness
        report = assess_promotion_readiness(service_id)
        return {
            "ok": True,
            **report.to_dict(),
        }
    except Exception as e:
        logger.error("Promotion assessment failed for %s: %s", service_id, e, exc_info=True)
        return {"ok": False, "error": str(e)}


# ── Promotion Lifecycle Tools ────────────────────────────────────────────────


def _promotion_create_request_impl(params: Dict) -> Dict:
    """Create a promotion request after readiness assessment."""
    from gaia_common.utils.promotion_request import (
        create_promotion_request, load_pending_request,
    )

    service_id = params.get("service_id")
    verdict = params.get("verdict")
    recommendation = params.get("recommendation")
    pipeline_cmd = params.get("pipeline_cmd")
    check_summary = params.get("check_summary")

    if not all([service_id, verdict, recommendation, pipeline_cmd, check_summary]):
        raise ValueError("All fields required: service_id, verdict, recommendation, pipeline_cmd, check_summary")

    # Reject if assessment verdict is not_ready
    if verdict == "not_ready":
        return {
            "ok": False,
            "error": "Cannot create promotion request with verdict 'not_ready'. "
                     "Fix issues and re-assess first.",
        }

    # Check for existing active request
    existing = load_pending_request(service_id)
    if existing:
        return {
            "ok": False,
            "error": f"Active request already exists: {existing.request_id} (status={existing.status}). "
                     "Resolve it before creating a new one.",
        }

    req = create_promotion_request(
        service_id=service_id,
        verdict=verdict,
        recommendation=recommendation,
        pipeline_cmd=pipeline_cmd,
        check_summary=check_summary,
    )
    return {
        "ok": True,
        "request_id": req.request_id,
        "status": req.status,
        "message": "Promotion request created. Awaiting human approval (Gate 1).",
    }


def _promotion_list_requests_impl(params: Dict) -> Dict:
    """List promotion requests with optional filters."""
    from gaia_common.utils.promotion_request import list_requests

    service_id = params.get("service_id")
    status_filter = params.get("status_filter")

    requests = list_requests(service_id=service_id, status_filter=status_filter)
    return {
        "ok": True,
        "count": len(requests),
        "requests": [
            {
                "request_id": r.request_id,
                "service_id": r.service_id,
                "status": r.status,
                "verdict": r.verdict,
                "requested_at": r.requested_at,
            }
            for r in requests
        ],
    }


def _promotion_request_status_impl(params: Dict) -> Dict:
    """Get full details of a specific promotion request."""
    from gaia_common.utils.promotion_request import load_request

    request_id = params.get("request_id")
    if not request_id:
        raise ValueError("request_id is required")

    req = load_request(request_id)
    if req is None:
        return {"ok": False, "error": f"Request not found: {request_id}"}

    return {
        "ok": True,
        **req.to_dict(),
    }


def _replace_impl(params: dict) -> dict:
    """Surgically replace text in a file with allowlist and safety checks."""
    path = params.get("file_path")
    old_string = params.get("old_string")
    new_string = params.get("new_string")
    allow_multiple = bool(params.get("allow_multiple", False))

    if not all([path, old_string is not None, new_string is not None]):
        raise ValueError("file_path, old_string, and new_string are required")

    # 1. Resolve and validate path: the same Production Lock, allowlist and
    # secret check as write_file
    p = _checked_write_path(path)

    if not p.is_file():
        raise ValueError(f"{path} is not a file")

    # 2. Perform the replacement
    content = p.read_text(encoding="utf-8")
    
    count = content.count(old_string)
    if count == 0:
        raise ValueError(f"Could not find exact match for: {old_string}")
    if count > 1 and not allow_multiple:
        raise ValueError(f"Found {count} occurrences of old_string. Set allow_multiple=True to replace all.")

    new_content = content.replace(old_string, new_string)

    # 3. [Sovereign Shield] Pre-compile check
    _validate_python_content(str(p), new_content)

    # 4. Save the file
    p.write_text(new_content, encoding="utf-8")

    logger.info(f"replace: modified {p} ({count} occurrences replaced)")
    _maybe_auto_reindex(p)
    return {"ok": True, "path": str(p), "count": count}