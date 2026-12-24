"""The Serenity run (hktt): a tiered resilience gate, run on a schedule.

Replaces the accumulating score. One run, one record at
/shared/serenity/runs/<id>.json (id = UTC start, %Y%m%d-%H%M%S). Serene =
the newest run passed within 168 h (serenity_manager.gate).

  Tier A, production, read-only:
    * a strict probe per tier (cognitive_validator: the right answer, no
      failure phrase, under the latency cap): her voice through gaia-core's
      /process_packet as a drill session, and Prime's engine directly
      (/v1/chat/completions on gaia-prime);
    * the promptfoo suites (persona, factuality, format), each held to its
      per-weights baseline: the first run on a set of weights records the
      pass rate, later runs fail a suite that drops more than
      SERENITY_PF_TOLERANCE below it (hktt.10).
  Tier B, candidates: for each candidate, a restart drill. Defensive
    Meditation scoped to that one container, `docker stop`, then the timing
    of the doctor noticing (its /status says unhealthy) and bringing it back;
    then the strict probe on a core candidate. A candidate the doctor doesn't
    bring back is started by the run and the drill fails.
  Tier C (operator-only drills) isn't part of the scheduled run.

Shares the drill lock with Simon Says (drill_lock). Everything here that
runs drills is behind SERENITY_RUN_ENABLED (default 0): with it off, POST
/serenity/run refuses and nothing is drilled.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from gaia_monkey import (cognitive_validator, drill_lock, linguistic_engine,
                         meditation_controller, serenity_manager)

log = logging.getLogger("gaia-monkey.serenity_run")

SHARED = Path(os.environ.get("SHARED_DIR", "/shared"))
BASELINES_DIR = SHARED / "serenity" / "baselines"
CORE_ENDPOINT = os.environ.get("CORE_ENDPOINT", "http://gaia-core:6415")
PRIME_ENDPOINT = os.environ.get("SERENITY_PRIME_ENDPOINT", "http://gaia-prime:7777")
DOCTOR_ENDPOINT = os.environ.get("DOCTOR_ENDPOINT", "http://gaia-doctor:6419")
LINEAGE_PATH = os.environ.get("SERENITY_LINEAGE_PATH", "/models/LINEAGE.json")
TIERS = ("A", "B")

CANDIDATE_HEALTH = {
    "gaia-core-candidate": "http://gaia-core-candidate:6415",
    "gaia-mcp-candidate": "http://gaia-mcp-candidate:8765",
}
PROBED_CANDIDATES = {"gaia-core-candidate"}


def enabled() -> bool:
    return os.environ.get("SERENITY_RUN_ENABLED", "0") == "1"


def _f(name: str, default: str) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def run_id(now: float | None = None) -> str:
    return datetime.fromtimestamp(now or time.time(), timezone.utc).strftime("%Y%m%d-%H%M%S")


def weights_key(given: str = "") -> str:
    """Which weights a baseline belongs to: the caller's (the doctor passes the
    LINEAGE.json fingerprint), else this container's view of LINEAGE.json."""
    key = given
    if not key:
        try:
            key = "lineage-" + hashlib.sha256(Path(LINEAGE_PATH).read_bytes()).hexdigest()[:12]
        except OSError:
            key = "unknown"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)[:80] or "unknown"


# ── Tier A ────────────────────────────────────────────────────────────────

def _probes() -> list[tuple[str, callable]]:
    max_s = _f("SERENITY_PROBE_MAX_S", "90")
    out = [("voice", lambda q: cognitive_validator.validate(CORE_ENDPOINT, max_s=max_s, question=q))]
    if PRIME_ENDPOINT:
        out.append(("prime", lambda q: cognitive_validator.validate_engine(PRIME_ENDPOINT, max_s=max_s, question=q)))
    return out


def probe_tiers(questions: int = 2) -> dict:
    """Each tier answers `questions` different questions; every one must pass."""
    out = {}
    qs = cognitive_validator.QUESTIONS[:max(1, questions)]
    for name, fn in _probes():
        answers = [fn(q) for q in qs]
        out[name] = {"passed": all(a["passed"] for a in answers), "answers": answers}
    return out


def _load_baseline(key: str) -> dict:
    try:
        return json.loads((BASELINES_DIR / f"{key}.json").read_text())
    except (OSError, ValueError):
        return {}


def _save_baseline(key: str, data: dict) -> None:
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = BASELINES_DIR / f"{key}.json.tmp"
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, BASELINES_DIR / f"{key}.json")


def judge_suites(results: list[dict], key: str, rid: str, rebaseline: bool = False,
                 tolerance: float | None = None) -> dict:
    """Hold each suite's pass rate to the baseline for these weights."""
    tol = _f("SERENITY_PF_TOLERANCE", "0.1") if tolerance is None else tolerance
    base = {} if rebaseline else _load_baseline(key)
    changed = False
    out = {}
    for r in results:
        suite = r.get("suite", "?")
        total = r.get("total") or 0
        if r.get("error") or not total:
            out[suite] = {"passed": False, "why": r.get("error") or "no results"}
            continue
        rate = round((r.get("passes") or 0) / total, 3)
        b = base.get(suite)
        if b is None:
            base[suite] = {"rate": rate, "run": rid, "at": time.time()}
            changed = True
            out[suite] = {"passed": True, "rate": rate, "baseline": rate, "why": "baseline recorded"}
        else:
            ok = rate >= b["rate"] - tol
            out[suite] = {"passed": ok, "rate": rate, "baseline": b["rate"],
                          "why": "" if ok else f"{rate:.0%} is below baseline {b['rate']:.0%} - {tol:.0%}",
                          "failed_assertions": r.get("failed_assertions", [])[:3]}
    if changed:
        _save_baseline(key, base)
    return out


def tier_a(key: str, rid: str, rebaseline: bool = False) -> dict:
    probes = probe_tiers()
    results = [asyncio.run(linguistic_engine.run_suite(s)) for s in linguistic_engine.SUITES]
    suites = judge_suites(results, key, rid, rebaseline)
    return {"passed": all(p["passed"] for p in probes.values()) and all(s["passed"] for s in suites.values()),
            "probes": probes, "suites": suites, "weights": key}


# ── Tier B ────────────────────────────────────────────────────────────────

def _healthy(url: str) -> bool:
    try:
        with urlopen(f"{url}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _doctor_sees_down(name: str) -> bool:
    try:
        with urlopen(f"{DOCTOR_ENDPOINT}/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
        return (st.get("services") or {}).get(name, {}).get("healthy") is False
    except Exception:
        return False


def _maintenance() -> bool:
    try:
        from gaia_monkey.scheduler import is_maintenance_active
        return bool(is_maintenance_active())
    except Exception:
        return False


def _wait(pred, limit_s: float, step: float) -> float | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        if pred():
            return round(time.monotonic() - t0, 1)
        time.sleep(step)
    return None


def restart_drill(name: str, sleep_step: float = 5.0) -> dict:
    url = CANDIDATE_HEALTH[name]
    entry = {"service": name, "passed": False}
    if not _healthy(url):
        entry["why"] = "unhealthy at the start"
        return entry
    meditation_controller.enter([name])
    try:
        stop = subprocess.run(["docker", "stop", name], capture_output=True, text=True, timeout=60)
        if stop.returncode != 0:
            entry["why"] = f"docker stop failed: {stop.stderr.strip()[:200]}"
            return entry
        t0 = time.monotonic()
        entry["detect_s"] = _wait(lambda: _doctor_sees_down(name), _f("SERENITY_DETECT_TIMEOUT", "420"), sleep_step)
        left = max(30.0, _f("SERENITY_RECOVER_TIMEOUT", "600") - (time.monotonic() - t0))
        back = _wait(lambda: _healthy(url), left, sleep_step)
        entry["recover_s"] = round(time.monotonic() - t0, 1) if back is not None else None
        entry["doctor_recovered"] = back is not None
        if back is None:
            subprocess.run(["docker", "start", name], capture_output=True, text=True, timeout=60)
            _wait(lambda: _healthy(url), 180, sleep_step)
        if name in PROBED_CANDIDATES and back is not None:
            entry["probe"] = cognitive_validator.validate(url, max_s=_f("SERENITY_CANDIDATE_PROBE_MAX_S", "180"))
        why = []
        if entry["detect_s"] is None:
            why.append("the doctor didn't notice it down")
        if not entry["doctor_recovered"]:
            why.append("the doctor didn't bring it back")
        if "probe" in entry and not entry["probe"]["passed"]:
            why.append("probe failed: " + "; ".join(entry["probe"].get("reasons") or []))
        entry["passed"] = not why
        entry["why"] = "; ".join(why)
        if entry["passed"]:
            serenity_manager.record_recovery("service_recovery", f"serenity run: {name}", True)
        return entry
    finally:
        meditation_controller.exit_meditation()


def tier_b(targets: list[str] | None = None) -> dict:
    names = targets or [t.strip() for t in os.environ.get(
        "SERENITY_TIER_B_TARGETS", "gaia-core-candidate,gaia-mcp-candidate").split(",") if t.strip()]
    if _maintenance():
        return {"passed": False, "why": "maintenance mode is on: the doctor won't restart anything", "drills": []}
    drills = []
    for name in names:
        if name not in CANDIDATE_HEALTH:   # candidates only, by construction
            drills.append({"service": name, "passed": False, "why": "not a known candidate"})
            continue
        drills.append(restart_drill(name))
    return {"passed": bool(drills) and all(d["passed"] for d in drills), "drills": drills}


# ── The run ───────────────────────────────────────────────────────────────

def write_record(record: dict) -> Path:
    serenity_manager.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = serenity_manager.RUNS_DIR / f"{record['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    os.replace(tmp, path)
    return path


def run(tiers=TIERS, reason: str = "manual", weights: str = "", rebaseline: bool = False,
        rid: str | None = None) -> dict:
    """One Serenity run. The caller holds the drill lock."""
    tiers = [t for t in TIERS if t in (tiers or TIERS)]
    rid = rid or run_id()
    record = {"id": rid, "reason": reason[:200], "tiers": tiers, "started_at": time.time(),
              "weights": weights_key(weights)}
    if "A" in tiers:
        try:
            record["tier_a"] = tier_a(record["weights"], rid, rebaseline)
        except Exception as e:
            record["tier_a"] = {"passed": False, "why": f"{type(e).__name__}: {e}"[:300]}
    if "B" in tiers:
        try:
            record["tier_b"] = tier_b()
        except Exception as e:
            record["tier_b"] = {"passed": False, "why": f"{type(e).__name__}: {e}"[:300]}
    record["failed"] = failures(record)
    # A run of only some tiers is recorded but doesn't make her Serene.
    record["complete"] = tiers == list(TIERS)
    record["passed"] = record["complete"] and not record["failed"]
    record["finished_at"] = time.time()
    write_record(record)
    serenity_manager.run_finished()
    log.info("🪷 Serenity run %s: %s%s", rid, "PASSED" if record["passed"] else "not passed",
             f" ({', '.join(record['failed'])})" if record["failed"] else "")
    return record


def failures(record: dict) -> list[str]:
    out = []
    a = record.get("tier_a")
    if a is not None:
        if a.get("why") and not a.get("passed"):
            out.append(f"A: {a['why']}")
        out += [f"A/probe/{n}" for n, p in (a.get("probes") or {}).items() if not p.get("passed")]
        out += [f"A/suite/{n}" for n, s in (a.get("suites") or {}).items() if not s.get("passed")]
    b = record.get("tier_b")
    if b is not None:
        if b.get("why") and not b.get("passed"):
            out.append(f"B: {b['why']}")
        out += [f"B/{d.get('service')}" for d in b.get("drills") or [] if not d.get("passed")]
    return out


def recent(limit: int = 10) -> list[dict]:
    try:
        paths = sorted(serenity_manager.RUNS_DIR.glob("*.json"), reverse=True)[:limit]
    except OSError:
        return []
    out = []
    for p in paths:
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        out.append({k: r.get(k) for k in ("id", "reason", "tiers", "passed", "complete", "failed",
                                           "weights", "started_at", "finished_at")})
    return out
