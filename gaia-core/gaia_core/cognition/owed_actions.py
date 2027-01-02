"""What she said she'd do and didn't (2027-01-02).

Asked for a drawing right after she answered its author, she said "Here is
the punk rocktopus" and called sketch(draw); the message had come in as
overheard chat, so the call was dropped and no picture went out. Nothing
told her.

Now a call dropped because the message seemed not to be for her is kept
here (session meta "owed": who asked, what, which tool; at most MAX, for
MAX_AGE_S). At the next quiet-spell sweep she's asked, in her inner voice,
once, whether to do it now; a yes answers that message again, as one to her.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("GAIA.OwedActions")

KEY = "owed"
MAX = 3
MAX_AGE_S = 24 * 3600
DUE_S = 600

# She said yes: the turn that answers the message again is hers to act on.
_due: Dict[str, Dict] = {}


def record(session_manager, session_id: str, asker: str, request: str, tool: str, action: str = "",
           now: Optional[float] = None) -> None:
    if not (session_id and request):
        return
    session = session_manager.get_or_create_session(session_id)
    owed = [o for o in (session.meta.get(KEY) or []) if o.get("request") != request]
    owed.append({"asker": asker or "someone", "request": request[:1500], "tool": tool, "action": action,
                 "at": now if now is not None else time.time()})
    session.meta[KEY] = owed[-MAX:]
    try:
        session_manager._save_state()
    except Exception:
        logger.debug("owed action not saved", exc_info=True)
    logger.info("session=%s: owed %s(%s) for %s", session_id, tool, action, asker)


def take(session_manager, session_id: str, now: Optional[float] = None) -> Optional[Dict]:
    """The oldest owed action still within MAX_AGE_S, removed from the list
    (she's asked once); stale ones go too."""
    session = session_manager.sessions.get(session_id) if hasattr(session_manager, "sessions") else None
    if session is None:
        return None
    t = now if now is not None else time.time()
    owed = [o for o in (session.meta.get(KEY) or []) if t - float(o.get("at", 0)) <= MAX_AGE_S]
    first = owed.pop(0) if owed else None
    if session.meta.get(KEY) or first:
        session.meta[KEY] = owed
        try:
            session_manager._save_state()
        except Exception:
            logger.debug("owed list not saved", exc_info=True)
    return first


def thought(o: Dict) -> str:
    what = f"{o.get('tool')}({o.get('action')})" if o.get("action") else str(o.get("tool"))
    return (f"Earlier {o.get('asker')} asked me: \"{o.get('request', '')[:600]}\"\n\n"
            f"I answered that I would, and reached for {what}, but it didn't go out: the message "
            "came in as if it weren't to me. Nothing was done. Do I want to do it now?")


def decide(o: Dict, generate: Callable[[List[dict]], str], session_id: str = "") -> Optional[bool]:
    """True/False, or None when no mind answered (asked again next time)."""
    from gaia_core.cognition.inner_monologue import ask_myself
    out = ask_myself(thought(o), generate, about="owed action", session_id=session_id,
                     label="DO IT", form="YES to do it now, or NOTHING", my_form="YES, or NOTHING")
    if not (out.get("raw") or "").strip():
        return None
    return bool(out["say"]) and out["say"].strip().lower().startswith("yes")


def pick(session_manager, session_id: str, generate: Callable[[List[dict]], str],
         now: Optional[float] = None) -> Optional[Dict]:
    """A missed-message pick for an owed action she wants to do, or None."""
    o = take(session_manager, session_id, now)
    if not o:
        return None
    yes = decide(o, generate, session_id)
    if yes is None:
        record(session_manager, session_id, o.get("asker", ""), o.get("request", ""), o.get("tool", ""),
               o.get("action", ""), now=float(o.get("at", 0)) or None)
        return None
    if not yes:
        logger.info("session=%s: owed %s for %s: she let it go", session_id, o.get("tool"), o.get("asker"))
        return None
    logger.info("session=%s: owed %s for %s: she'll do it now", session_id, o.get("tool"), o.get("asker"))
    _due[session_id] = dict(o, yes_at=now if now is not None else time.time())
    return {"text": o["request"], "speaker": o.get("asker"), "owed": True}


def _plain(text: str) -> str:
    return " ".join((text or "").split()).lower()


def due(session_id: str, user_input: str, now: Optional[float] = None) -> Optional[Dict]:
    """The owed action this turn answers (the same message, within DUE_S of
    her yes), removed once taken; else None."""
    o = _due.get(session_id)
    if not o:
        return None
    t = now if now is not None else time.time()
    if t - float(o.get("yes_at", 0)) > DUE_S:
        _due.pop(session_id, None)
        return None
    want, have = _plain(o.get("request", "")), _plain(user_input)
    if not want or not (have.startswith(want[:200]) or want.startswith(have[:200])):
        return None
    return _due.pop(session_id, None)
