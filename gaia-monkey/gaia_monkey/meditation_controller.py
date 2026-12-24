"""Defensive Meditation Controller: time-boxed chaos testing mode.

hktt.2: a drill entered meditation and never left it, so it lingered the full
30 minutes, and while it was on the doctor relaxed checks on *production*
services too (restart limit, CUDA probe, Serenity breaks). Now:

  * the flag names the containers being drilled ("targets"); the doctor
    relaxes its checks for those only (doctor.py _is_meditation_active(name)),
  * the drill that entered it exits it when the drill ends (main._inject_chaos,
    serenity_run tier B),
  * the flag carries started + max_duration, so a monkey that dies mid-drill
    doesn't leave it on: the doctor treats an expired flag as off.
"""
import json
import logging
import os
import time
from pathlib import Path

log = logging.getLogger("gaia-monkey.meditation")

DEFENSIVE_MEDITATION_MAX = 1800  # 30 minutes
_defensive_meditation_start: float | None = None
_targets: list[str] = []

_FLAG_PATH = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "defensive_meditation.json"


def enter(targets: list[str] | None = None):
    """Enter meditation for `targets` (container names). With no targets the
    doctor relaxes nothing: a meditation has to say what it drills."""
    global _defensive_meditation_start, _targets
    _defensive_meditation_start = time.monotonic()
    _targets = sorted(set(targets or []))
    log.info("🧘 DEFENSIVE MEDITATION entered for %s (max %ds)", _targets or "no containers",
             DEFENSIVE_MEDITATION_MAX)
    _write_flag(True)


def exit_meditation():
    global _defensive_meditation_start, _targets
    _defensive_meditation_start = None
    _targets = []
    log.info("🧘 DEFENSIVE MEDITATION ended — normal restrictions restored")
    _write_flag(False)


def is_active() -> bool:
    if _defensive_meditation_start is None:
        return False
    elapsed = time.monotonic() - _defensive_meditation_start
    if elapsed > DEFENSIVE_MEDITATION_MAX:
        exit_meditation()
        return False
    return True


def targets() -> list[str]:
    return list(_targets) if is_active() else []


def get_status() -> dict:
    active = is_active()
    elapsed = 0.0
    if active and _defensive_meditation_start is not None:
        elapsed = time.monotonic() - _defensive_meditation_start
    return {
        "active": active,
        "targets": list(_targets) if active else [],
        "elapsed_seconds": round(elapsed, 1) if active else 0,
        "max_duration": DEFENSIVE_MEDITATION_MAX,
    }


def _write_flag(active: bool):
    try:
        _FLAG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {"active": active}
        if active:
            data["started"] = time.time()
            data["max_duration"] = DEFENSIVE_MEDITATION_MAX
            data["targets"] = list(_targets)
        _FLAG_PATH.write_text(json.dumps(data))
    except Exception:
        log.debug("Failed to write meditation flag", exc_info=True)
