# app/utils/mcp_client.py
"""
GAIA MCP-Lite Client

This module is responsible for dispatching sidecar actions from a CognitionPacket
to the MCP-lite server.
"""

import logging
import os
import requests
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from gaia_core.config import Config

from gaia_common.protocols.cognition_packet import CognitionPacket
from gaia_core.config import get_config
config = get_config()

logger = logging.getLogger("GAIA.MCPClient")

# Low-level JSON-RPC call
def _normalize_endpoint(ep: str) -> str:
    """Ensure the base endpoint includes /jsonrpc for RPC calls."""
    if not ep:
        return ep
    if ep.endswith("/jsonrpc"):
        return ep
    # If it already ends with a path (e.g., /approve_action), leave as-is for non-RPC callers.
    if ep.endswith(("/approve_action", "/request_approval", "/pending_approvals", "/cancel_action")):
        return ep
    if ep.endswith("/"):
        return ep + "jsonrpc"
    return ep + "/jsonrpc"


def _rpc_outcome(body: Any) -> Dict:
    """A JSON-RPC reply as call_jsonrpc's {ok, response[, error]}.

    qgws: a tool that ran and failed ({"ok": false, "error": ...} as its
    result) is a failed call, not a successful one — callers and the outcome
    ledger read `ok`, and recorded these as successes. `response` is kept so
    a caller can still read the tool's own fields (hint, gaia_code)."""
    result = body.get("result") if isinstance(body, dict) else None
    if isinstance(result, dict) and result.get("ok") is False:
        return {"ok": False, "error": str(result.get("error") or "tool reported failure"),
                "response": body}
    return {"ok": True, "response": body}


class TurnParamsError(RuntimeError):
    """The turn's drill mark or speaker could not be worked out; the call
    is not sent without them."""


def turn_params(params: Dict, session_id: str = "") -> Dict:
    """The call's params with what this turn adds: the drill mark (2nzm.2: a
    drill's calls are checked but write nothing) and who asked (2nzm.7).

    The session is the caller's if given, else this thread's turn, else the
    request's (a turn's work on other threads: 8wom, the semantic probe's
    direct calls carried neither, so drills refreshed lookup memory).

    Raises TurnParamsError when either can't be worked out: a call never
    goes out without who asked."""
    try:
        from gaia_common.utils.drill import is_drill_session
        from gaia_core.models.turn_context import current_session
        _sid = session_id or current_session()
        if is_drill_session(_sid):
            params = {**(params or {}), "_drill": _sid}
        # 2nzm.7: who asked, for gaia-mcp's authority check. Set here, last, so
        # nothing the model wrote into the call can claim to be Azrael.
        params = {**(params or {}), "_speaker": speaker_of(_sid)}
    except Exception as exc:
        logger.warning("turn_params: could not mark the call (%s); not sending it", exc, exc_info=True)
        raise TurnParamsError(str(exc)) from exc
    return params


def speaker_of(session_id: str) -> Dict:
    """The speaker gaia-mcp is told about, for a call made for `session_id`
    (the format is domain_tools.BACKGROUND_SPEAKER's). No session: her own
    background work, marked as such. A session with no known speaker fails
    closed (someone, not Azrael)."""
    from gaia_common.utils.domain_tools import BACKGROUND_SPEAKER
    from gaia_core.models.turn_context import speaker_for
    if not session_id:
        return dict(BACKGROUND_SPEAKER)
    who = speaker_for(session_id)
    if who is None:
        return {"operator": False, "id": f"session:{session_id}", "who": "someone"}
    return {"operator": bool(who.get("operator")), "id": who.get("id"), "who": who.get("who")}


def call_jsonrpc(method: str, params: Dict, endpoint: str = None, timeout: int = None) -> Dict:
    try:
        params = turn_params(params)
    except TurnParamsError as exc:
        return {"ok": False, "error": f"call not sent: who asked could not be determined ({exc})"}
    result = _call_jsonrpc(method, params, endpoint, timeout)
    _note_for_turn(method, params, result)
    return result


def _note_for_turn(method: str, params: Dict, result: Dict) -> None:
    """9nxd: tell the outcome ledger what this turn's code called, so a reply's
    claim of an action can be checked against it. Calls made by code (a told
    fact kept in the palace) never pass through a tool_execution record."""
    try:
        from gaia_core.models.turn_context import turn_ids
        session_id = turn_ids().get("session_id")
        if not session_id:
            return
        inner = result.get("response") if isinstance(result, dict) else None
        if isinstance(inner, dict) and isinstance(inner.get("result"), dict):
            inner = inner["result"]
        ok = bool(isinstance(result, dict) and result.get("ok")) and not (
            isinstance(inner, dict) and inner.get("ok") is False)
        from gaia_core.cognition import outcome_ledger
        outcome_ledger.note_call(session_id, method, str((params or {}).get("action") or ""), ok)
    except Exception:
        logger.debug("call_jsonrpc: turn note failed (non-fatal)", exc_info=True)


def _call_jsonrpc(method: str, params: Dict, endpoint: str = None, timeout: int = None) -> Dict:
    timeout = timeout or int(config.get_timeout("MCP_DEFAULT", 20))
    ep_raw = endpoint or os.getenv("MCP_LITE_ENDPOINT") or config.get_endpoint("mcp")
    ep = _normalize_endpoint(ep_raw)
    if not ep:
        return {"ok": False, "error": "MCP endpoint not configured"}
    from gaia_core.cognition.campaign_scope import scope as _campaign_scope
    params = _campaign_scope(method, params)   # DM-only campaign entries: decided by code
    payload = {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": datetime.now(timezone.utc).isoformat()}
    try:
        r = requests.post(ep, json=payload, timeout=timeout)
        if r.status_code == 403:
            # 2nzm.7: refused for who asked (a T2 action, not Azrael): no
            # approval to request, the answer is no.
            try:
                _body = r.json()
                _err = _body.get("error") if isinstance(_body, dict) else None
            except ValueError:
                _err = None
            _err = _err if isinstance(_err, dict) else {}
            _data = _err.get("data") if isinstance(_err.get("data"), dict) else {}
            if _data.get("authority") is True:
                logger.info("call_jsonrpc: '%s' refused: %s", method, _err.get("message"))
                return {"ok": False, "error": _err.get("message") or "Not allowed for this speaker."}
            # Sensitive tool — route through approval flow with auto-pending
            logger.info(f"call_jsonrpc: '{method}' requires approval (403). Requesting auto-approval.")
            approval_result = request_approval_via_mcp(
                method=method,
                params={**(params or {}), "_allow_pending": True}
            )
            # /request_approval answers ok:true with an action_id when it
            # PARKS the call: nothing ran. That used to be read as
            # "auto-approved", so every gated call (shell, writes) looked like
            # it had run, its approval ticket became the "result", and the
            # model narrated the (then server-generated) challenge code
            # (Discord, 2026-11-10). Only a real result means it ran.
            # GAIA_Project-96xm: there's no server-generated challenge to
            # hand back anymore — approval is a human TOTP code, which GAIA
            # never has, so a pending action is always a genuine human-gate.
            if approval_result.get("ok") and "result" in approval_result:
                # Auto-approved (MCP_BYPASS=true) — result is in the response
                return {"ok": True, "response": approval_result.get("result")}
            elif approval_result.get("action_id"):
                # Pending approval — return info so caller can handle it
                return {
                    "ok": False,
                    "pending_approval": True,
                    "action_id": approval_result.get("action_id"),
                    "proposal": approval_result.get("proposal", ""),
                    "error": f"'{method}' requires human approval (action_id={approval_result.get('action_id')})"
                }
            else:
                return {"ok": False, "error": f"Approval request failed: {approval_result.get('error', 'unknown')}"}
        r.raise_for_status()
        return _rpc_outcome(r.json())
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] call_jsonrpc failed: {e}")
        # HA fallback: try candidate MCP if configured and not in maintenance.
        # Use the structured maintenance check (auto-cleans orphaned legacy
        # flags) rather than reading /shared/ha_maintenance directly — past
        # incident: stale legacy flag suppressed fallbacks for 9 hours.
        try:
            from gaia_common.utils.maintenance import is_maintenance_active as _is_maint
            _maint = _is_maint()
        except ImportError:
            _maint = Path("/shared/maintenance_mode.json").exists()
        fallback_ep = os.getenv("MCP_FALLBACK_ENDPOINT", "")
        if fallback_ep and not _maint:
            fb_ep = _normalize_endpoint(fallback_ep)
            try:
                logger.warning("MCP primary failed, attempting fallback: %s", fb_ep)
                fb_r = requests.post(fb_ep, json=payload, timeout=timeout)
                fb_r.raise_for_status()
                logger.info("MCP fallback succeeded")
                return _rpc_outcome(fb_r.json())
            except Exception as fb_e:
                logger.error("MCP fallback also failed: %s", fb_e)
        return {"ok": False, "error": str(e)}
    except Exception as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] call_jsonrpc failed: {e}")
        try:
            logger.error(f"[{datetime.now(timezone.utc).isoformat()}] full error response: {r.json()}")
        except Exception:
            pass
        return {"ok": False, "error": str(e)}

def execute_limb(domain: str, action: str, params: Dict = None, **kwargs) -> Dict:
    """Execute a capability via the unified domain.action interface.

    Sends the request as a JSON-RPC call with the domain as the method
    and the action embedded in params. The CapabilityEngine on gaia-mcp
    handles resolution and dispatch.

    Args:
        domain: Capability domain (e.g. "file", "web", "knowledge")
        action: Action within the domain (e.g. "read", "search")
        params: Action parameters
        **kwargs: Passed to call_jsonrpc (endpoint, timeout)

    Returns:
        Dict with ok, response/error keys.
    """
    rpc_params = dict(params or {})
    rpc_params["action"] = action
    return call_jsonrpc(method=domain, params=rpc_params, **kwargs)


def dispatch_sidecar_limbs(packet: "CognitionPacket", config: "Config") -> List[Dict]:
    """
    Dispatches all sidecar actions in a packet to the MCP-lite server.

    Args:
        packet: The CognitionPacket containing the actions to dispatch.
        config: The application configuration.

    Returns:
        A list of results from the server for each action.
    """
    if not config.constants.get("MCP_LITE_ENABLED") or not packet.response.sidecar_actions:
        return []

    endpoint = config.get_endpoint("mcp")
    if not endpoint:
        logger.error("MCP endpoint is not configured. Cannot dispatch actions.")
        return []

    results = []
    for i, action in enumerate(packet.response.sidecar_actions):
        request_id = f"{packet.header.packet_id}-{i}"

        # Defensive: ensure params is a dict
        params: Dict[str, Any] = action.params or {}
        if not isinstance(params, dict):
            logger.warning(f"[{datetime.now(timezone.utc).isoformat()}] action.params is not a dict, coercing to {{}} for request {request_id}")
            params = {}

        # Allow optional model/token options to be passed without breaking older callers.
        # Accept either top-level keys 'token_options' or 'model_options' inside params.
        token_opts = None
        if "token_options" in params:
            token_opts = params.get("token_options")
        elif "model_options" in params:
            token_opts = params.get("model_options")

        # Build RPC params while keeping original params safe
        rpc_params = dict(params)
        if token_opts is not None:
            # Only forward if it's a mapping; otherwise ignore to avoid sending invalid data
            if isinstance(token_opts, dict):
                rpc_params["token_options"] = token_opts
            else:
                logger.warning(f"[{datetime.now(timezone.utc).isoformat()}] Ignoring non-dict token_options for request {request_id}")
        from gaia_core.cognition.campaign_scope import scope as _campaign_scope
        rpc_params = _campaign_scope(action.action_type, rpc_params,
                                     getattr(getattr(packet, "header", None), "session_id", None) or None)

        payload = {
            "jsonrpc": "2.0",
            "method": action.action_type,
            "params": rpc_params,
            "id": request_id
        }

        ts = datetime.now(timezone.utc).isoformat()
        logger.info(f"[{ts}] Dispatching action to MCP server: method={action.action_type} id={request_id} params_keys={list(rpc_params.keys())}")

        try:
            response = requests.post(endpoint, json=payload, timeout=int(config.get_timeout("MCP_DEFAULT", 20)))
            if response.status_code == 403:
                # Sensitive tool — route through approval flow with auto-pending
                logger.info(f"[{ts}] Action '{action.action_type}' requires approval (403). Routing to approval flow.")
                approval_result = request_approval_via_mcp(
                    method=action.action_type,
                    params={**rpc_params, "_allow_pending": True}
                )
                results.append({
                    "id": request_id,
                    "dispatched_at": ts,
                    "pending_approval": True,
                    "action_id": approval_result.get("action_id"),
                    "proposal": approval_result.get("proposal"),
                })
                continue
            response.raise_for_status()
            try:
                data = response.json()
            except Exception:
                data = {"raw": response.text}
            results.append({"id": request_id, "dispatched_at": ts, "response": data})
        except requests.exceptions.RequestException as e:
            error_msg = f"Failed to dispatch action '{action.action_type}' to MCP server: {e}"
            logger.error(f"[{datetime.now(timezone.utc).isoformat()}] {error_msg}")
            results.append({
                "jsonrpc": "2.0",
                "error": {"code": -32000, "message": error_msg},
                "id": request_id,
                "dispatched_at": ts,
            })
    
    return results


## --- High-level MCP primitives used by the codebase ---------------------
def ai_read(path: str) -> Dict:
    """Read a file via the MCP abstraction. Returns a dict with fields (ok, content, error)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            content = fh.read()
        ts = datetime.now(timezone.utc).isoformat()
        logger.info(f"[{ts}] MCP.ai_read: read {path} ({len(content)} bytes)")
        return {"ok": True, "op": "ai.read", "path": path, "content": content, "read_at": ts}
    except FileNotFoundError as e:
        # Not there yet is a state, not a failure: the rescue helper's fact
        # store (agent_memory.json) logged an ERROR every turn until a first fact.
        logger.debug("MCP.ai_read: %s does not exist", path)
        return {"ok": False, "op": "ai.read", "path": path, "error": str(e), "missing": True}
    except Exception as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] MCP.ai_read failed for {path}: {e}")
        return {"ok": False, "op": "ai.read", "path": path, "error": str(e)}


_WRITABLE_DIRS = ("/sandbox/", "/shared/", "/knowledge/", "/tmp/", "/logs/")


def _auto_reindex_kb_write(resolved_path: str) -> None:
    """If ``resolved_path`` is under ``/knowledge/<kb>/`` and that KB has an
    initialized vector store, fire add_document so the new content is
    immediately searchable. Non-fatal — never raises.
    """
    try:
        from pathlib import Path
        from gaia_common.utils.vector_indexer import VectorIndexer
        knowledge_root = Path("/knowledge").resolve()
        rel = Path(resolved_path).resolve().relative_to(knowledge_root)
        if len(rel.parts) < 2 or rel.parts[0] == "vector_store":
            return
        kb_name = rel.parts[0]
        if not (knowledge_root / "vector_store" / kb_name).exists():
            return
        VectorIndexer.instance(kb_name).add_document(resolved_path)
        logger.info("MCP.ai_write auto-reindex: added %s to KB '%s'", resolved_path, kb_name)
    except (ValueError, RuntimeError):
        return
    except Exception as e:
        logger.warning("MCP.ai_write auto-reindex failed (non-fatal): %s", e)


def ai_write(path: str, content: str) -> Dict:
    """Write a file via the MCP abstraction. Returns a dict with ok and metadata.

    Security: Writes are restricted to allowed directories to prevent
    arbitrary filesystem modification.

    On success, when the path is under /knowledge/<kb>/ and that KB has an
    initialized vector store, fires VectorIndexer.add_document so the new
    document is immediately searchable without a separate tool call.
    """
    resolved = os.path.realpath(path)
    if not any(resolved.startswith(d) for d in _WRITABLE_DIRS):
        logger.warning(f"MCP.ai_write blocked: {path} resolves to {resolved} (outside allowed dirs)")
        return {"ok": False, "op": "ai.write", "path": path, "error": "Write blocked: path outside allowed directories"}
    try:
        dirname = os.path.dirname(resolved)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as fh:
            fh.write(content)
        ts = datetime.now(timezone.utc).isoformat()
        logger.info(f"[{ts}] MCP.ai_write: wrote {resolved} ({len(content)} bytes)")
        _auto_reindex_kb_write(resolved)
        return {"ok": True, "op": "ai.write", "path": resolved, "bytes": len(content), "written_at": ts}
    except Exception as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] MCP.ai_write failed for {resolved}: {e}")
        return {"ok": False, "op": "ai.write", "path": resolved, "error": str(e)}


def ai_execute(command: str, timeout: int = 30, shell: bool = False, dry_run: bool = False) -> Dict:
    """Execute a shell command via MCP. Returns dict with stdout/stderr/returncode.

    Note: Use with caution. The MCP layer can enforce dry_run or safety checks at a later stage.
    """
    import subprocess
    import shlex

    if dry_run:
        logger.warning(f"[{datetime.now(timezone.utc).isoformat()}] MCP.ai_execute (dry_run): {command}")
        return {"ok": True, "op": "ai.execute", "command": command, "dry_run": True, "stdout": "", "stderr": ""}

    try:
        cmd = command if shell else shlex.split(command)
        res = subprocess.run(cmd, shell=shell, check=False, capture_output=True, text=True, timeout=timeout)
        ts = datetime.now(timezone.utc).isoformat()
        logger.info(f"[{ts}] MCP.ai_execute: ran command (rc={res.returncode}) command={command}")
        return {"ok": True, "op": "ai.execute", "command": command, "returncode": res.returncode, "stdout": res.stdout, "stderr": res.stderr, "executed_at": ts}
    except subprocess.TimeoutExpired as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] MCP.ai_execute timeout: {e}")
        return {"ok": False, "op": "ai.execute", "command": command, "error": "timeout", "detail": str(e)}
    except Exception as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] MCP.ai_execute failed: {e}")
        return {"ok": False, "op": "ai.execute", "command": command, "error": str(e)}


def embedding_query(query: str, top_k: int = 5, knowledge_base_name: str = "system") -> Dict:
    """Proxy to the vector indexer for embeddings/nearest neighbor queries.

    Returns a dict with `ok` and `results` list. If vector_indexer is unavailable, returns error.
    """
    try:
        from gaia_common.utils.vector_indexer import VectorIndexer
        vi = VectorIndexer.instance(knowledge_base_name)
        results = vi.query(query, top_k=top_k)
        ts = datetime.now(timezone.utc).isoformat()
        logger.info(f"[{ts}] MCP.embedding_query: got {len(results)} results for query")
        return {"ok": True, "op": "embedding.query", "query": query, "results": results, "queried_at": ts}
    except Exception as e:
        logger.error(f"[{datetime.now(timezone.utc).isoformat()}] MCP.embedding_query failed: {e}")
        return {"ok": False, "op": "embedding.query", "query": query, "error": str(e)}


## --- Approval helpers (client-side) -------------------------------------
def request_approval_via_mcp(method: str, params: Dict) -> Dict:
    """Ask the MCP server to create a pending action requiring human approval.

    Returns: {"ok": True, "action_id": str, ...} or error dict. No challenge
    is returned (GAIA_Project-96xm) -- confirmation is the human's own
    6-digit TOTP code, not anything the server hands out.
    """
    # Prefer explicit environment override so containers can target the mcp sidecar by name
    endpoint = _normalize_endpoint(os.getenv("MCP_LITE_ENDPOINT") or config.get_endpoint("mcp"))
    if not endpoint:
        logger.error("MCP endpoint not configured for approval request")
        return {"ok": False, "error": "no endpoint"}

    url = endpoint.replace('/jsonrpc', '/request_approval')
    try:
        # Allow callers to pass a special _allow_pending param inside params to opt-in
        allow_pending = False
        if isinstance(params, dict) and params.get("_allow_pending") is True:
            allow_pending = True
            # Remove internal flag when sending to server body top-level for clarity
            params = dict(params)
            params.pop("_allow_pending", None)

        ttl = None
        if isinstance(params, dict) and "_ttl_seconds" in params:
            params = dict(params)
            ttl = params.pop("_ttl_seconds")
        # Who asked: callers that went through call_jsonrpc already carry it;
        # her own requests (self-improvement, self-review) get it here.
        if isinstance(params, dict) and "_speaker" not in params:
            try:
                from gaia_core.models.turn_context import current_session
                params = {**params, "_speaker": speaker_of(current_session())}
            except Exception:
                logger.debug("approval request: speaker unavailable", exc_info=True)
        payload: Dict[str, Any] = {"method": method, "params": params}
        if allow_pending:
            payload["allow_pending"] = True
        if ttl:
            payload["ttl_seconds"] = ttl

        logger.info(f"Requesting MCP approval: url={url} method={method} allow_pending={allow_pending}")
        # Inter-service HMAC auth — without these headers MCP's AuthMiddleware
        # returns 401, breaking every approval-gated tool call (write_file,
        # ai_write, shell, etc.). The /request_approval path is not in MCP's
        # _PUBLIC_PATHS, so signing is required when GAIA_SERVICE_KEY is set.
        try:
            from gaia_common.utils.service_auth import auth_headers as _auth_h
            _hdrs = _auth_h("POST", "/request_approval")
        except Exception:
            _hdrs = {}
        r = requests.post(url, json=payload, headers=_hdrs, timeout=10)
        if r.status_code in (400, 403, 422):
            # 96xm: the call couldn't run even if approved (a path outside the
            # writable volumes, a blast-shield block), or it can't be approved
            # for who asked; no human is asked.
            return {"ok": False, "error": _body_error(r), **({"authority": True} if r.status_code == 403 else {})}
        r.raise_for_status()
        data = r.json()
        # Include any human-friendly proposal text and timestamps if provided by server
        return {
            "ok": True,
            "action_id": data.get("action_id"),
            "proposal": data.get("proposal"),
            "created_at": data.get("created_at"),
            "expiry": data.get("expiry"),
        }
    except Exception as e:
        logger.error(f"Failed to request approval via MCP: {e}")
        return {"ok": False, "error": str(e)}


def _signed(method: str, path: str) -> Dict[str, str]:
    """Inter-service HMAC headers for an MCP path outside its _PUBLIC_PATHS
    ({} when auth is off). Unsigned, MCP's AuthMiddleware answers 401."""
    try:
        from gaia_common.utils.service_auth import auth_headers as _auth_h
        return _auth_h(method, path)
    except Exception:
        logger.debug("MCP auth headers unavailable; sending unsigned", exc_info=True)
        return {}


def _body_error(r) -> str:
    try:
        return str(r.json().get("error") or r.text)[:500]
    except Exception:
        return (r.text or f"HTTP {r.status_code}")[:500]


def approve_action_via_mcp(action_id: str, approval: str, speaker: Dict = None) -> Dict:
    """Submit the human's current TOTP code to the MCP server to execute a
    pending action (GAIA_Project-96xm; `approval` used to be a
    server-generated challenge string reversed by hand).

    Returns the execution result dict on success.
    """
    endpoint = _normalize_endpoint(os.getenv("MCP_LITE_ENDPOINT") or config.get_endpoint("mcp"))
    if not endpoint:
        logger.error("MCP endpoint not configured for approval submit")
        return {"ok": False, "error": "no endpoint"}

    url = endpoint.replace('/jsonrpc', '/approve_action')
    try:
        logger.info(f"Submitting MCP approval: url={url} action_id={action_id}")
        # Signed like /request_approval: unsigned, every approval-gated call
        # (the reflex list_files/list_tree, ai_write) failed with 401.
        # `speaker`: who sent the code; gaia-mcp approves Azrael's codes only.
        body: Dict[str, Any] = {"action_id": action_id, "approval": approval}
        if speaker is not None:
            body["speaker"] = speaker
        r = requests.post(url, json=body,
                          headers=_signed("POST", "/approve_action"), timeout=10)
        if r.status_code == 403:
            return {"ok": False, "error": _body_error(r)}
        r.raise_for_status()
        return {"ok": True, "result": r.json()}
    except Exception as e:
        logger.error(f"Failed to submit approval via MCP: {e}")
        return {"ok": False, "error": str(e)}


def cancel_action_via_mcp(action_id: str) -> Dict:
    """Drop a pending action in gaia-mcp so no code can approve it (twxs)."""
    endpoint = _normalize_endpoint(os.getenv("MCP_LITE_ENDPOINT") or config.get_endpoint("mcp"))
    if not endpoint:
        return {"ok": False, "error": "no endpoint"}
    url = endpoint.replace('/jsonrpc', '/cancel_action')
    try:
        r = requests.post(url, json={"action_id": action_id},
                          headers=_signed("POST", "/cancel_action"), timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.warning(f"Failed to cancel MCP action {action_id}: {e}")
        return {"ok": False, "error": str(e)}


def get_pending_action(action_id: str) -> Dict:
    """Fetch pending approvals list from MCP and return the entry matching action_id, or None."""
    endpoint = _normalize_endpoint(os.getenv("MCP_LITE_ENDPOINT") or config.get_endpoint("mcp"))
    if not endpoint:
        logger.error("MCP endpoint not configured for getting pending approvals")
        return {"ok": False, "error": "no endpoint"}

    url = endpoint.replace('/jsonrpc', '/pending_approvals')
    try:
        r = requests.get(url, headers=_signed("GET", "/pending_approvals"),
                         timeout=int(config.get_timeout("HTTP_QUICK", 5)))
        r.raise_for_status()
        data = r.json()
        pending = data.get("pending") or []
        for p in pending:
            if p.get("action_id") == action_id:
                return {"ok": True, "entry": p}
        return {"ok": False, "error": "not found"}
    except Exception as e:
        logger.error(f"Failed to fetch pending approvals: {e}")
        return {"ok": False, "error": str(e)}


def discover(endpoint: str = None, timeout: int = None) -> Dict:
    """Structured discovery of MCP capabilities.

    Tries (best-effort) several discovery approaches and returns a concise
    dict: {ok: bool, methods: [name,...], raw: <short snippet>, error: <msg>}
    """
    timeout = timeout or int(config.get_timeout("HTTP_QUICK", 3))
    try:
        if endpoint is None:
            endpoint = os.getenv("MCP_LITE_ENDPOINT") or config.get_endpoint("mcp")
        if not endpoint:
            return {"ok": False, "error": "no endpoint configured"}

        # 1) Try JSON-RPC methods that the MCP server exposes. The MCP server
        # implemented in this repo exposes a 'list_tools' JSON-RPC method which
        # returns an array of tool names. Try a few common variants and
        # normalize the response from either a top-level list or a {'result': ...}
        try:
            jsonrpc_candidates = ["list_tools", "rpc.discover", "system.listMethods", "list_methods"]
            for jmethod in jsonrpc_candidates:
                payload = {"jsonrpc": "2.0", "method": jmethod, "params": {}, "id": f"discover-{jmethod}"}
                try:
                    r = requests.post(endpoint, json=payload, timeout=timeout)
                except Exception:
                    r = None
                if not r:
                    continue
                if not r.ok:
                    # continue trying other candidate methods
                    continue
                try:
                    data = r.json()
                except Exception:
                    # not JSON, skip
                    continue

                # Normalize common JSON-RPC shapes: {'result': [...] } or top-level list/object
                result = None
                if isinstance(data, dict) and 'result' in data:
                    result = data['result']
                else:
                    result = data

                methods = []
                if isinstance(result, list):
                    methods = [str(x) for x in result]
                elif isinstance(result, dict):
                    # look for a 'methods' key or fall back to dict keys
                    if 'methods' in result and isinstance(result['methods'], list):
                        methods = [m.get('name') if isinstance(m, dict) else str(m) for m in result['methods']]
                    else:
                        # maybe it's a mapping of tool->metadata; return the keys
                        methods = list(result.keys())

                return {"ok": True, "methods": methods, "raw": str(data)[:400], "endpoint": endpoint, "jsonrpc_method": jmethod}
        except Exception:
            pass

        # If initial attempts failed, try common service hostnames / port fallbacks.
        try_hosts = []
        try:
            # Normalize endpoint to base URL
            base = endpoint
            if base.endswith('/jsonrpc'):
                base = base[:-8]
            # Try service name used in docker-compose
            try_hosts.append(base)
            # Common replacements
            if 'localhost' in base or '127.0.0.1' in base:
                try_hosts.append(base.replace('localhost', 'gaia-mcp'))
                try_hosts.append(base.replace('127.0.0.1', 'gaia-mcp'))
            # try common docker-compose service name directly
            try_hosts.append(config.get_endpoint("mcp").replace('/jsonrpc', ''))
            # try with explicit /jsonrpc appended
            try_hosts = list(dict.fromkeys(try_hosts))
        except Exception:
            try_hosts = []

        for host in try_hosts:
            for suffix in ['/jsonrpc', '/capabilities', '/methods', '/request_approval']:
                url = host + suffix
                try:
                    r = requests.post(url, json={"jsonrpc": "2.0", "method": "rpc.discover", "params": {}, "id": "discover"}, timeout=timeout) if suffix == '/jsonrpc' else requests.get(url, timeout=timeout)
                    if r.ok:
                        try:
                            payload = r.json()
                            if isinstance(payload, dict) and 'methods' in payload and isinstance(payload['methods'], list):
                                methods = [m.get('name') if isinstance(m, dict) else str(m) for m in payload['methods']]
                                return {"ok": True, "methods": methods, "raw": str(payload)[:400], "endpoint": url}
                            elif isinstance(payload, dict):
                                return {"ok": True, "methods": list(payload.keys()), "raw": str(payload)[:400], "endpoint": url}
                            elif isinstance(payload, list):
                                return {"ok": True, "methods": [str(x) for x in payload], "raw": str(payload)[:400], "endpoint": url}  # type: ignore[attr-defined]
                        except Exception:
                            return {"ok": True, "methods": [], "raw": r.text[:400], "endpoint": url}
                except Exception:
                    continue

        # 2) Try REST-like discovery endpoints
        for p in ["/capabilities", "/methods", "/jsonrpc"]:
            try:
                url = endpoint.replace('/jsonrpc', p)
                r = requests.get(url, timeout=timeout)
                if r.ok:
                    try:
                        payload = r.json()
                        if isinstance(payload, dict):
                            if 'methods' in payload and isinstance(payload['methods'], list):
                                methods = [m.get('name') if isinstance(m, dict) else str(m) for m in payload['methods']]
                                return {"ok": True, "methods": methods, "raw": str(payload)[:400]}
                            else:
                                return {"ok": True, "methods": list(payload.keys()), "raw": str(payload)[:400]}
                        elif isinstance(payload, list):
                            return {"ok": True, "methods": [str(x) for x in payload], "raw": str(payload)[:400]}  # type: ignore[attr-defined]
                    except Exception:
                        return {"ok": True, "methods": [], "raw": r.text[:400]}
            except Exception:
                continue

        return {"ok": False, "error": "no discovery info"}
    except Exception as e:
        logger.error(f"MCP discovery failed: {e}")
        return {"ok": False, "error": str(e)}