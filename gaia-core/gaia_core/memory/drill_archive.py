"""Drill sessions leave her session store for the drill archive (2nzm.4).

Drill turns (Simon Says, probes, the doctor's cognitive battery) run through
the same path as any conversation, so they land in sessions.json: 959 of 969
sessions there were drills on 2026-12-01. Kept there they slow everything
that reads the store and sit beside her real conversations as if they were
some. Here they move to /shared/simon_says/archive/sessions/<label>/, one
file per session, kept whole: she reviews them on purpose, as drills, in
sleep (drill_review), never in ordinary recall.
"""
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from gaia_common.utils.drill import is_drill_session

logger = logging.getLogger("GAIA.DrillArchive")
ARCHIVE_DIR = Path("/shared/simon_says/archive/sessions")


def _last_ts(sess) -> float:
    try:
        ts = sess.last_message_timestamp()
        if ts is None:
            return 0.0
        return ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
    except Exception:
        return 0.0


def archive_drill_sessions(session_manager, prefix: str = "", label: str = "",
                           idle_s: float = 0.0, archive_dir: Path = ARCHIVE_DIR,
                           prefixes: tuple = ()) -> dict:
    """Move drill sessions (only those starting with `prefix`, if given, and
    quiet for `idle_s`) out of the session store. Returns what moved.
    `prefixes` sweeps other sessions no person is in instead (samvega
    replays, service diagnostics: tzaa), to their own archive_dir."""
    now = time.time()
    label = label or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dest = archive_dir / label
    moved = []
    for sid in list(getattr(session_manager, "sessions", {}) or {}):
        ours = sid.startswith(tuple(prefixes)) if prefixes else is_drill_session(sid)
        if not ours or (prefix and not sid.startswith(prefix)):
            continue
        sess = session_manager.sessions[sid]
        if idle_s and now - _last_ts(sess) < idle_s:
            continue   # a run may still be using it
        try:
            dest.mkdir(parents=True, exist_ok=True)
            data = sess.to_dict() if hasattr(sess, "to_dict") else dict(sess)
            (dest / f"{sid[:150]}.json").write_text(json.dumps(data, indent=1, default=str, ensure_ascii=False))
        except Exception:
            logger.warning("drill archive: could not write %s; left in place", sid, exc_info=True)
            continue
        del session_manager.sessions[sid]
        moved.append(sid)
    if moved:
        session_manager._save_state()
        logger.info("Drill archive: %d session(s) moved to %s", len(moved), dest)
    return {"moved": len(moved), "dir": str(dest)}
