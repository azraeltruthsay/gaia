"""The authority tiers Azrael approved, pinned (2nzm.6, 2026-12-01).

The tiers live in one place, gaia_common's DOMAIN_TOOLS. gaia-doctor deploys
any code change whose tests pass, so a change to who may do what would take
effect unreviewed. Here gaia-mcp, which enforces the tiers, pins the set
Azrael approved and enforces the stricter of the pin and the code:

  - a tightening in code holds at once;
  - a loosening, or an action the pin hasn't seen (T3 until then), waits
    until Azrael adopts the new set with his authenticator code
    (manage(adopt_authority), itself T3).

The pin is signed with a key only gaia-mcp mounts (/run/secrets is
Blast-Shielded from her shell and file tools), so nothing else can write
one that's accepted. A missing pin is pinned from the code on start and
marked unconfirmed until Azrael adopts it (the doctor alarms meanwhile). A
pin whose signature fails is not trusted: every action needs his code until
he adopts.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from gaia_common.utils import domain_tools as dt

logger = logging.getLogger("GAIA.MCP.AuthorityPin")

# compose sets /authority/pinned.json: a volume only gaia-mcp mounts. On the
# shared volume anything could delete the pin, and gaia-mcp would re-pin from
# the code at its next start (rdq1, 2026-12-01).
PIN_PATH = Path(os.environ.get("AUTHORITY_PIN_PATH", "/authority/pinned.json"))
ADOPTIONS_PATH = PIN_PATH.with_name("adoptions.jsonl")
KEY_PATHS = (os.environ.get("GAIA_MCP_PIN_KEY_FILE", ""), "/run/secrets/gaia_mcp_pin_key")
FIRST_START = "first start (unconfirmed)"
BY_AZRAEL = "Azrael (authenticator code)"

_state: Dict[str, Any] = {"status": "not loaded"}


def _key() -> Optional[bytes]:
    for p in KEY_PATHS:
        if p and os.path.isfile(p):
            try:
                k = Path(p).read_text().strip()
                if k:
                    return k.encode()
            except OSError:
                pass
    return None


def _sign(body: Dict[str, Any], key: bytes) -> str:
    return hmac.new(key, json.dumps(body, sort_keys=True).encode(), hashlib.sha256).hexdigest()


def _tool_names() -> list:
    try:
        from gaia_mcp import tools
        return sorted(tools.TOOL_NAMES)
    except Exception:
        logger.warning("Could not read gaia-mcp's tool names for the pin", exc_info=True)
        return []


def _names_hash(names: list) -> str:
    return hashlib.sha256(json.dumps(sorted(names)).encode()).hexdigest()


def _write(tiers: Dict[str, str], by: str, key: bytes) -> Dict[str, Any]:
    names = _tool_names()
    body = {"tiers": tiers, "hash": dt.tier_map_hash(tiers), "by": by,
            "legacy": dt.legacy_names(), "tool_names": names, "tool_names_hash": _names_hash(names),
            "pinned_at": datetime.now(timezone.utc).isoformat()}
    PIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PIN_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({**body, "sig": _sign(body, key)}, indent=1, sort_keys=True))
    tmp.replace(PIN_PATH)
    return body


def _sensitive_refresh() -> None:
    """gaia-mcp's legacy-name gate is a set built at import; it follows the pin.
    Updated in place: server.py holds the same set object."""
    try:
        from gaia_mcp import tools
        tools.SENSITIVE_TOOLS.clear()
        tools.SENSITIVE_TOOLS.update(dt.sensitive_legacy_tools() | {"ai_write"})
    except Exception:
        logger.warning("Could not refresh SENSITIVE_TOOLS from the pin", exc_info=True)


def apply() -> Dict[str, Any]:
    """Load the pin and make it the one enforced. Called at gaia-mcp start."""
    global _state
    code = dt.tier_map()
    key = _key()
    if key is None:
        dt.set_pin(None)
        _state = {"status": "no key", "code_hash": dt.tier_map_hash(code),
                  "note": "gaia_mcp_pin_key isn't mounted: the code's tiers stand, unpinned"}
        logger.error("Authority pin: no signing key; tiers are NOT pinned")
        _sensitive_refresh()
        return _state
    if not PIN_PATH.exists():
        body = _write(code, FIRST_START, key)
        logger.warning("Authority pin: none found; pinned the code's tiers, unconfirmed until Azrael adopts")
        return _settle(body, code)
    try:
        raw = json.loads(PIN_PATH.read_text())
        sig = raw.pop("sig", "")
        ok = hmac.compare_digest(sig, _sign(raw, key))
    except Exception:
        raw, ok = {}, False
    if not ok:
        dt.set_pin({})   # nothing trusted: every action is T3 until adopted
        _state = {"status": "untrusted", "code_hash": dt.tier_map_hash(code),
                  "note": "the pin's signature failed: every action needs Azrael's code until he adopts"}
        logger.error("Authority pin: signature failed; every action now needs approval")
        _sensitive_refresh()
        return _state
    return _settle(raw, code)


def _settle(body: Dict[str, Any], code: Dict[str, str]) -> Dict[str, Any]:
    global _state
    dt.set_pin(body["tiers"], body.get("legacy") or {})
    changes = dt.tier_changes(body["tiers"], code)
    # The set of tool names gaia-mcp runs is part of what Azrael approved: a
    # name added or removed shows until he adopts.
    names = _tool_names()
    pinned_names = body.get("tool_names")
    if pinned_names is None:
        changes.append({"what": "tool names", "pinned": "-", "code": _names_hash(names)[:12],
                        "change": "new"})
    elif _names_hash(pinned_names) != _names_hash(names):
        added = sorted(set(names) - set(pinned_names))
        gone = sorted(set(pinned_names) - set(names))
        changes.append({"what": "tool names", "pinned": f"{len(pinned_names)} names",
                        "code": f"{len(names)} names (+{','.join(added[:8]) or '-'}; "
                                f"-{','.join(gone[:8]) or '-'})",
                        "change": "removed" if gone and not added else "new"})
    _state = {"status": "matches" if not changes else "differs",
              "pinned_hash": body["hash"], "code_hash": dt.tier_map_hash(code),
              "by": body.get("by"), "pinned_at": body.get("pinned_at"),
              "confirmed": body.get("by") == BY_AZRAEL, "changes": changes}
    if changes:
        logger.warning("Authority pin: code differs from the approved tiers (%d change(s)); "
                       "the stricter holds until Azrael adopts: %s", len(changes),
                       "; ".join(f"{c['what']} {c['pinned']}->{c['code']}" for c in changes[:8]))
    _sensitive_refresh()
    return _state


def state() -> Dict[str, Any]:
    return dict(_state)


def changes_text() -> str:
    """What adopting would change, for the approval request Azrael sees."""
    if _state.get("status") == "untrusted":
        return "The pinned tiers failed their signature; adopting re-pins every tier as the code has it."
    ch = _state.get("changes") or []
    head = "" if _state.get("confirmed") else "Confirms the tiers pinned on first start. "
    if not ch:
        return head + "No tier changes."
    return head + "Changes: " + "; ".join(f"{c['what']} {c['pinned']} -> {c['code']} ({c['change']})" for c in ch[:20])


def adopt(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Pin the code's tiers as approved. Reached only through approval with
    Azrael's code (manage(adopt_authority) is T3)."""
    key = _key()
    if key is None:
        return {"ok": False, "error": "gaia_mcp_pin_key isn't mounted; nothing to sign the pin with"}
    code = dt.tier_map()
    before = dict(_state)
    body = _write(code, BY_AZRAEL, key)
    after = _settle(body, code)
    record = {"at": body["pinned_at"], "action": "manage.adopt_authority", "tier": "T3",
              "hash": body["hash"], "previous_hash": before.get("pinned_hash"),
              "changes": before.get("changes") or [], "by": BY_AZRAEL}
    try:
        with ADOPTIONS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        logger.warning("Could not record the adoption", exc_info=True)
    logger.warning("Authority pin: Azrael adopted tiers %s (%d change(s))", body["hash"][:12],
                   len(record["changes"]))
    return {"ok": True, "adopted": body["hash"], "changes": record["changes"], "status": after["status"]}
