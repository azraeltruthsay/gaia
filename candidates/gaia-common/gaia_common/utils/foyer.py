"""The palace foyer: how things stood, kept over time (gjuh.9, part 1).

Her world state is rendered live into every turn and never recalled. The
foyer keeps a snapshot of it about every 40 minutes (the clock, what changed,
the doctor's concerns, which mind is where), so "what was going on when X
happened?" has an answer later. Written by code; read-only; two weeks kept.

The palace's system wing shows it as one shelf per day (room system/foyer,
palace_library generator "foyer").
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("GAIA.Foyer")

FOYER_PATH = Path(os.environ.get("FOYER_PATH", "/shared/system/foyer.jsonl"))
MIN_INTERVAL_S = int(os.environ.get("FOYER_INTERVAL_SECONDS", "1800"))
KEEP_DAYS = 14
# The snapshot's standing lines (what she can do, where her documents are)
# don't change from one snapshot to the next; the foyer keeps what does.
_KEEP_PREFIXES = ("Clock:", "User's local time", "Body:", "Changes", "Wellness:", "Minds:")


def _lines() -> List[str]:
    from gaia_common.utils.world_state import format_world_state_snapshot
    text = format_world_state_snapshot() or ""
    return [ln.strip() for ln in text.splitlines() if ln.strip().startswith(_KEEP_PREFIXES)]


def _last_ts(path: Path) -> Optional[float]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 8192))
            tail = fh.read().decode("utf-8", "replace").splitlines()
        return float(json.loads(tail[-1]).get("ts", 0)) if tail else None
    except (OSError, ValueError, IndexError):
        return None


def _prune(path: Path, now: float) -> None:
    cutoff = now - KEEP_DAYS * 86400
    keep = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(raw).get("ts", 0) >= cutoff:
                keep.append(raw)
        except ValueError:
            continue
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
    os.replace(tmp, path)


def snapshot(path: Optional[Path] = None, now: Optional[float] = None, force: bool = False,
             lines: Optional[List[str]] = None) -> bool:
    """Append one snapshot if the last is older than MIN_INTERVAL_S. Never
    raises: the foyer must not break the heartbeat that calls it."""
    path = Path(path or os.environ.get("FOYER_PATH") or FOYER_PATH)
    now = now or time.time()
    try:
        last = None if force else _last_ts(path)
        if last is not None and now - last < MIN_INTERVAL_S:
            return False
        rows = lines if lines is not None else _lines()
        if not rows:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": now, "lines": rows}, ensure_ascii=False) + "\n")
        if path.stat().st_size > 2 * 1024 * 1024:
            _prune(path, now)
        return True
    except Exception:  # noqa: BLE001 - see docstring
        logger.debug("foyer snapshot failed", exc_info=True)
        return False


def read(path: Optional[Path] = None, days: int = KEEP_DAYS, now: Optional[float] = None) -> List[dict]:
    path = Path(path or os.environ.get("FOYER_PATH") or FOYER_PATH)
    cutoff = (now or time.time()) - days * 86400
    out = []
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if row.get("ts", 0) >= cutoff:
                out.append(row)
    except OSError:
        return []
    return out
