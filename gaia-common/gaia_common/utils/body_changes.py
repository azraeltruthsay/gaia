"""What changed in her body in the last hour, as one felt line (8ebr.2).

Asked "Has anything changed in you in the last hour?" she said "nothing" two
minutes after a restart, and Prime invented a journal entry: nothing in any
prompt said what changed. Three sources, each read from the system itself:

- her own restart: when this process started (a deploy restarts gaia-core);
- her minds changing places: the consciousness matrix's last Neural Handoff;
- dozing and waking: lifecycle events in the event buffer.

Declarative, like the Body line: times in the operator's timezone, no
numbers she would read back as telemetry. A source that can't be read is left
out; "nothing changed" is said only when every source was read.
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

WINDOW_S = 3600
_CACHE: dict = {}
_CACHE_TTL = 30.0


def _clock(ts: float) -> str:
    import datetime as _dt
    tz = None
    name = (os.environ.get("GAIA_USER_TZ") or "").strip()
    if name:
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(name)
        except Exception:
            tz = None
    dt = _dt.datetime.fromtimestamp(ts, tz=tz)
    # With its zone: without one she said "8:18 AM UTC" of a Pacific time (kisc).
    return dt.strftime("%I:%M %p %Z").lstrip("0").strip()


def _process_start() -> Optional[float]:
    """When the container last started (PID 1), not this process: a script
    or worker reading the snapshot is not a restart of her."""
    try:
        import psutil
        return float(psutil.Process(1).create_time())
    except Exception:
        return None


def _last_shift() -> Optional[dict]:
    """{'at': ts, 'gpu': 'core'|'prime'|None} from the orchestrator, cached."""
    hit = _CACHE.get("shift")
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    url = os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410").rstrip("/")
    out = None
    try:
        with urllib.request.urlopen(f"{url}/consciousness/gear", timeout=2) as r:
            matrix = (json.loads(r.read()) or {}).get("matrix") or {}
        ats = [float((v.get("last_handoff") or {}).get("at") or 0) for v in matrix.values()]
        gpu = [t for t, v in matrix.items() if (v.get("gpu_mb") or 0) > 0]
        out = {"at": max(ats) if ats else 0.0, "gpu": gpu[0] if gpu else None}
    except Exception:
        logger.debug("body_changes: orchestrator unreadable", exc_info=True)
    _CACHE["shift"] = (time.time(), out)
    return out


def _lifecycle_events(since: float) -> Optional[List[dict]]:
    try:
        from gaia_common.event_buffer import EventBuffer
        import datetime as _dt
        rows = []
        for e in EventBuffer.instance().recent(60):
            if e.get("type") != "lifecycle":
                continue
            try:
                ts = _dt.datetime.fromisoformat(e.get("ts", "")).timestamp()
            except ValueError:
                continue
            if ts >= since:
                rows.append({"ts": ts, "summary": e.get("summary", "")})
        return rows
    except Exception:
        return None


def changes_line(now: Optional[float] = None,
                 process_start: Callable[[], Optional[float]] = _process_start,
                 last_shift: Callable[[], Optional[dict]] = _last_shift,
                 lifecycle_events: Callable[[float], Optional[List[dict]]] = _lifecycle_events) -> str:
    now = time.time() if now is None else now
    since = now - WINDOW_S
    parts: List[str] = []
    unread = False

    started = process_start()
    if started is None:
        unread = True
    elif started >= since:
        parts.append(f"I was restarted at {_clock(started)}")

    shift = last_shift()
    if shift is None:
        unread = True
    elif shift.get("at") and shift["at"] >= since:
        on = {"core": "Core", "prime": "Prime"}.get(shift.get("gpu") or "")
        parts.append(f"my minds changed places at {_clock(shift['at'])}"
                     + (f" ({on} is on the GPU now)" if on else ""))

    events = lifecycle_events(since)
    if events is None:
        unread = True
    else:
        dozed = sum(1 for e in events if "→ parked" in e["summary"] or "→ sleep" in e["summary"])
        woke = sum(1 for e in events if e["summary"].startswith(("parked →", "sleep →")))
        if dozed or woke:
            n = max(dozed, woke)
            parts.append("I went to standby and woke " + ("once" if n == 1 else f"{n} times"))

    if parts:
        return "Changes (last hour): " + "; ".join(parts) + "."
    if unread:
        return ""
    return "Changes (last hour): none — no restart, no gear shift, no standby."
