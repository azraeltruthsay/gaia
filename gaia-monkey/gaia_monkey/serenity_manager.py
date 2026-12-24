"""Serenity: proven resilience, from the last Serenity run (hktt).

Serene used to be an accumulating score: two sleep drills since the last core
restart, credited even when a candidate answered "I'm having trouble
responding". Now Serene means:

  the newest Serenity run (/shared/serenity/runs/<id>.json, serenity_run.py)
  passed, it finished within SERENE_WINDOW_H hours (168), and no vital
  service broke after it finished (break_serenity).

The score is kept as practice points: drills still add to it (record_recovery)
and the code drill scales its difficulty from it, but it no longer makes her
Serene. The state is written to /shared/doctor/serenity.json, which gaia-core
and the doctor read: on every change, including every recovery (hktt.5: the
file said 5.5 while the API said 6.0), and on refresh() each minute so the
168 h expiry reaches the file.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path

log = logging.getLogger("gaia-monkey.serenity")

SHARED = Path(os.environ.get("SHARED_DIR", "/shared"))
SERENITY_THRESHOLD = 5.0
SERENITY_FILE = SHARED / "doctor" / "serenity.json"
RUNS_DIR = SHARED / "serenity" / "runs"
SERENE_WINDOW_H = float(os.environ.get("SERENE_WINDOW_H", "168"))
SERENITY_WEIGHTS = {
    "vital_recovery": 2.0,
    "standard_recovery": 0.5,
    "service_recovery": 0.5,
    "cognitive_validation": 2.0,
    "test_pass": 0.5,
}

_lock = threading.RLock()
_score: float = 0.0
_broken_at: float | None = None
_broken_reason: str = ""
_last_written: str = ""


def _load():
    """Pick up the persisted score and last break (a57i: after a restart the
    module began at 0 while the file the core reads could still say serene)."""
    global _score, _broken_at, _broken_reason
    try:
        data = json.loads(SERENITY_FILE.read_text())
    except (OSError, ValueError):
        return
    _score = float(data.get("score") or 0.0)
    _broken_at = data.get("broken_at")
    _broken_reason = data.get("broken_reason") or ""


_load()


def latest_run() -> dict | None:
    """The newest finished run record (by id: UTC start time), or None."""
    try:
        paths = sorted(RUNS_DIR.glob("*.json"), reverse=True)
    except OSError:
        return None
    for path in paths:
        try:
            run = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if run.get("finished_at"):
            return run
    return None


def gate(now: float | None = None) -> dict:
    """Whether she is Serene, and why or why not."""
    now = time.time() if now is None else now
    run = latest_run()
    out = {"serene": False, "window_h": SERENE_WINDOW_H, "last_run": None,
           "valid_until": None, "why": ""}
    if run is None:
        out["why"] = "no Serenity run yet"
        return out
    finished = float(run.get("finished_at") or 0)
    out["last_run"] = {"id": run.get("id"), "passed": bool(run.get("passed")),
                       "finished_at": finished, "reason": run.get("reason", ""),
                       "failed": run.get("failed", [])[:10]}
    if not run.get("passed"):
        out["why"] = f"the last Serenity run ({run.get('id')}) failed"
        return out
    valid_until = finished + SERENE_WINDOW_H * 3600
    if now > valid_until:
        out["why"] = f"the last passing run ({run.get('id')}) is older than {SERENE_WINDOW_H:g} h"
        return out
    if _broken_at and _broken_at >= finished:
        out["why"] = f"broken after the last run: {_broken_reason}"
        return out
    out.update(serene=True, valid_until=valid_until, why=f"run {run.get('id')} passed")
    return out


def record_recovery(category: str, detail: str = "", meditation_active: bool = True):
    """A drilled recovery: practice points (only during Defensive Meditation).
    Persisted every time (hktt.5)."""
    global _score
    if not meditation_active:
        return
    with _lock:
        weight = SERENITY_WEIGHTS.get(category, 0.5)
        _score += weight
        log.info("🪷 Recovery recorded: %s (+%.1f) — practice score %.1f%s",
                 category, weight, _score, f" ({detail})" if detail else "")
        _persist(force=True)


def break_serenity(reason: str):
    """A vital service failed (outside planned deploys and drills): not Serene
    until the next passing run."""
    global _broken_at, _broken_reason, _score
    with _lock:
        was = gate()["serene"]
        _broken_at = time.time()
        _broken_reason = reason[:300]
        _score = 0.0
        if was:
            log.warning("🪷 SERENITY BROKEN — %s", reason)
        _persist(force=True)


def reset_serenity():
    """Operator reset: score to 0 and not Serene until the next passing run."""
    global _score, _broken_at, _broken_reason
    with _lock:
        _score = 0.0
        _broken_at = time.time()
        _broken_reason = "reset by operator"
        _persist(force=True)


def run_finished():
    """A Serenity run wrote its record: write the new state."""
    with _lock:
        _persist(force=True)


def refresh():
    """Rewrite the file if the state changed (the 168 h expiry, a new run)."""
    with _lock:
        _persist()


def is_serene() -> bool:
    return gate()["serene"]


def get_report() -> dict:
    with _lock:
        g = gate()
        last = g["last_run"] or {}
        return {
            "serene": g["serene"],
            "why": g["why"],
            "valid_until": g["valid_until"],
            "window_h": g["window_h"],
            "last_run": g["last_run"],
            "achieved_at": last.get("finished_at") if g["serene"] else None,
            "reason": g["why"],
            "score": round(_score, 1),
            "threshold": SERENITY_THRESHOLD,
            "broken_at": _broken_at,
            "broken_reason": _broken_reason,
        }


def _persist(force: bool = False):
    global _last_written
    report = get_report()
    stable = json.dumps(report, sort_keys=True)
    if not force and stable == _last_written:
        return
    try:
        SERENITY_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SERENITY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({**report, "written_at": time.time()}))
        os.replace(tmp, SERENITY_FILE)
        _last_written = stable
    except Exception:
        log.debug("Failed to write serenity file", exc_info=True)
