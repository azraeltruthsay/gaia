"""Stop a reply on request (!abort in Discord, a button on the web).

Authority comes from the channel, never the words: the person whose turn it
is may stop it (their own DM, or the speaker the transport named for the
session's current turn), and so may the operator. Only that session's
generations stop: the engines abort by session (gaia-engine abort_request),
so other people's replies and her other work go on. (GAIA_Project-yj81.1)"""
from __future__ import annotations

import logging
import os
import re
from typing import Tuple

logger = logging.getLogger("GAIA.StopTurn")

ENGINES = {
    "core": os.environ.get("TURN_ABORT_CORE_ENDPOINT", "http://localhost:8092"),
    "prime": os.environ.get("TURN_ABORT_PRIME_ENDPOINT", "http://gaia-prime:7777"),
}


def may_stop(session_id: str, requester: dict) -> Tuple[bool, str]:
    """Whether `requester` ({"source", "user_id"}, from the transport) may stop
    the reply on `session_id`."""
    from gaia_core.models.turn_context import speaker_for
    source = str((requester or {}).get("source") or "")
    user_id = str((requester or {}).get("user_id") or "")
    if source == "web":
        return True, "the dashboard is the operator's"
    if not (source and user_id):
        return False, "no requester"
    operator = os.environ.get("GAIA_OPERATOR_DISCORD_ID", "").strip()
    if source == "discord" and operator and user_id == operator:
        return True, "operator"
    if source == "discord" and session_id == f"discord_dm_{user_id}":
        return True, "their own DM"
    spoke = speaker_for(session_id) or {}
    if spoke.get("id") == f"{source}:{user_id}":
        return True, "their turn"
    return False, "not their reply"


def _abort_engine(base: str, session_id: str) -> dict:
    import requests
    try:
        r = requests.post(f"{base}/inference/abort", json={"session_id": session_id}, timeout=3)
        return r.json() if r.ok else {"ok": False, "status": r.status_code}
    except Exception as e:
        return {"ok": False, "error": type(e).__name__}


def stop(session_id: str, turn_in_flight: bool) -> dict:
    """Stop the session's reply: its running generations end with what they
    have, and the rest of its turn starts none."""
    from gaia_core.models.turn_context import abort_session
    if turn_in_flight:
        abort_session(session_id)
    engines = {name: _abort_engine(base, session_id) for name, base in ENGINES.items()}
    stopped = any(e.get("aborted") for e in engines.values())
    logger.info("Stop requested for %s: turn in flight=%s, generations stopped=%s",
                session_id, turn_in_flight, stopped)
    return {"ok": True, "turn_in_flight": turn_in_flight, "stopped": stopped or turn_in_flight,
            "engines": engines}


# un85: after a stop her model calls return nothing, and the fallbacks for an
# empty reply filled the record with "I'm having trouble responding right
# now", which recall and the second mind read as a failure.
STOPPED_MARK = "*(stopped)*"
STOPPED_EMPTY = "*(stopped before I answered)*"
_FALLBACK_RE = re.compile(
    r"I'm having trouble (?:responding right now\. Please try again\."
    r"|putting that into words right now — mind asking me again in a moment\?)")


def stopped_record(text: str) -> str:
    """What a stopped turn keeps: what she had said before the stop, marked
    as stopped, without the fallback lines that filled the gap."""
    kept = _FALLBACK_RE.sub("", text or "").replace(STOPPED_MARK, "").strip()
    return f"{kept}\n{STOPPED_MARK}" if kept else STOPPED_EMPTY
