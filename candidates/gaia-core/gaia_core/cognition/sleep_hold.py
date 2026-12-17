"""Hold her sleep tasks for a while (GAIA_Project-ybe1).

A practice run on Prime sets Prime's one global adapter; her sleep tasks
call Prime with none, which cleared it mid-answer (9 re-asks in one run,
2026-12-15). A hold keeps the sleep scheduler from starting tasks until it
expires: each request holds at most MAX_S, so a run that dies can't leave
her sleep off. Unlike maintenance mode, the doctor keeps healing.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

MAX_S = 3600
_LOCK = threading.Lock()
_HOLD: dict = {}


def hold(seconds: float, reason: str = "", by: str = "") -> Optional[dict]:
    """Hold for `seconds` (capped at MAX_S) from now; 0 or less releases."""
    with _LOCK:
        _HOLD.clear()
        if seconds > 0:
            now = time.time()
            _HOLD.update(until=now + min(float(seconds), MAX_S), reason=reason, by=by, at=now)
        return dict(_HOLD) or None


def held(now: Optional[float] = None) -> Optional[dict]:
    """The hold, while it lasts."""
    now = time.time() if now is None else now
    with _LOCK:
        if _HOLD and _HOLD["until"] > now:
            return dict(_HOLD)
        _HOLD.clear()
        return None
