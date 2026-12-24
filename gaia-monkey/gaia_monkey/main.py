"""gaia-monkey — Adversarial Chaos Service.

Port 6420. Manages Defensive Meditation, Serenity State, and Chaos Drills.
Extracted from gaia-doctor to allow operational flexibility and linguistic chaos.
"""
import asyncio
import json
import logging
import os
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from gaia_monkey import (
    chaos_engine,
    drill_lock,
    linguistic_engine,
    meditation_controller,
    scheduler,
    serenity_manager,
    serenity_run,
    simon_says,
)

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [gaia-monkey] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("gaia-monkey")

# Drill history (in-memory, last 50)
_drill_history: list[dict] = []


DEFAULT_DRILL_TARGETS = ["gaia-core-candidate", "gaia-mcp-candidate"]


def _drill_targets(targets) -> list[str]:
    """The asked-for targets, or the default candidates."""
    if isinstance(targets, str):
        targets = [targets]
    return [t for t in (targets or DEFAULT_DRILL_TARGETS) if isinstance(t, str)]


def _container_drill_in_meditation(targets: list[str]) -> dict:
    """A container drill inside a Defensive Meditation scoped to the targets it
    may drill, left when the drill ends (hktt.2: it lingered 30 min and the
    doctor relaxed checks on production meanwhile)."""
    drillable = [t for t in targets if chaos_engine.target_problem(t) is None]
    entered = not meditation_controller.is_active()
    if entered:
        meditation_controller.enter(drillable)
    try:
        return chaos_engine.run_container_drill(targets)
    finally:
        if entered:
            meditation_controller.exit_meditation()


def _record(result: dict) -> dict:
    result["timestamp"] = time.time()
    _drill_history.append(result)
    if len(_drill_history) > 50:
        _drill_history.pop(0)
    return result


async def _inject_chaos(config: dict):
    """Pick and run a drill type based on config. Called by scheduler."""
    drill_types = config.get("drill_types", ["container"])
    targets = _drill_targets(config.get("targets"))

    drill_type = random.choice(drill_types)
    log.info("🐒 Injecting chaos: drill_type=%s targets=%s", drill_type, targets)

    if drill_type == "container":
        result = await asyncio.to_thread(_container_drill_in_meditation, targets)
    elif drill_type == "code":
        # A throwaway copy (hktt.4): nothing to relax, so no meditation.
        result = await asyncio.to_thread(chaos_engine.run_code_drill, targets)
    elif drill_type == "linguistic":
        result = await linguistic_engine.run_suite("persona")
    else:
        result = {"error": f"unknown drill type: {drill_type}"}

    result["drill_type"] = drill_type
    return _record(result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("gaia-monkey starting on port 6420")
    scheduler.set_inject_fn(_inject_chaos)
    asyncio.create_task(scheduler.run_background())
    yield
    log.info("gaia-monkey shutting down")


app = FastAPI(lifespan=lifespan, title="gaia-monkey")

# Service signatures: every route but /health and /status (SERVICE_AUTH_MODE
# log|enforce, default log), and the monkey's own calls are signed.
from gaia_monkey import service_auth_link  # noqa: E402

service_auth_link.install(app)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "gaia-monkey"}


@app.get("/status")
async def status():
    return {
        "service": "gaia-monkey",
        "meditation": meditation_controller.get_status(),
        "serenity": serenity_manager.get_report(),
        **scheduler.get_status(),
        "recent_history": _drill_history[-5:],
    }


@app.get("/config")
async def get_config():
    return scheduler.load_config()


CONFIG_KEYS = {"mode", "enabled", "drill_types", "schedule_interval_hours", "random_min_hours",
               "random_max_hours", "persistent_cooldown_minutes", "targets"}
DRILL_TYPES = {"container", "code", "linguistic"}


def config_problem(body: dict) -> str | None:
    """Why a config update is refused (security audit S16: /config took any
    keys, including production targets for the scheduled drills)."""
    if not isinstance(body, dict):
        return "body must be an object"
    unknown = set(body) - CONFIG_KEYS
    if unknown:
        return f"unknown keys: {sorted(unknown)}"
    if "mode" in body and body["mode"] not in ("triggered", "scheduled", "random", "persistent"):
        return f"unknown mode: {body['mode']!r}"
    if "drill_types" in body and (not isinstance(body["drill_types"], list)
                                  or not set(body["drill_types"]) <= DRILL_TYPES or not body["drill_types"]):
        return f"drill_types must be a non-empty list of {sorted(DRILL_TYPES)}"
    if "targets" in body:
        if not isinstance(body["targets"], list):
            return "targets must be a list"
        bad = [t for t in body["targets"] if chaos_engine.target_problem(t)]
        if bad:
            return f"targets refused: {bad}"
    for k in ("schedule_interval_hours", "random_min_hours", "random_max_hours", "persistent_cooldown_minutes"):
        if k in body and (not isinstance(body[k], (int, float)) or body[k] <= 0):
            return f"{k} must be a positive number"
    return None


@app.post("/config")
async def set_config(body: dict):
    problem = config_problem(body)
    if problem:
        raise HTTPException(400, problem)
    current = scheduler.load_config()
    current.update(body)
    scheduler.save_config(current)
    return {"status": "saved", "config": current}


@app.post("/chaos/inject")
async def inject_chaos(body: dict = {}):
    """Pick drill type per config and fire."""
    config = scheduler.load_config()
    # Allow override from request body
    if body.get("drill_types"):
        config["drill_types"] = body["drill_types"]
    if body.get("targets"):
        config["targets"] = body["targets"]
    result = await _inject_chaos(config)
    return result


@app.post("/chaos/drill")
async def chaos_drill(body: dict = {}):
    """Container-level fault injection (candidates only)."""
    targets = _drill_targets(body.get("targets"))
    result = await asyncio.to_thread(_container_drill_in_meditation, targets)
    result["drill_type"] = "container"
    return _record(result)


@app.post("/chaos/code")
async def chaos_code(body: dict = {}):
    """Semantic code fault injection."""
    targets = body.get("targets")
    difficulty = body.get("difficulty")
    result = await asyncio.to_thread(chaos_engine.run_code_drill, targets, difficulty)
    return _record(result)


@app.post("/chaos/linguistic")
async def chaos_linguistic(body: dict = {}):
    """PromptFoo linguistic evaluation."""
    suite = body.get("suite", "persona")
    result = await linguistic_engine.run_suite(suite)
    result["drill_type"] = "linguistic"
    result["timestamp"] = time.time()
    _drill_history.append(result)
    if len(_drill_history) > 50:
        _drill_history.pop(0)
    return result


@app.get("/chaos/history")
async def chaos_history(limit: int = 20):
    return {"history": _drill_history[-limit:]}


@app.post("/meditation/enter")
async def meditation_enter(body: dict | None = None):
    """{"targets": [...]}: the candidates the doctor relaxes its checks for."""
    targets = _drill_targets((body or {}).get("targets"))
    bad = [t for t in targets if chaos_engine.target_problem(t)]
    if bad:
        raise HTTPException(400, f"targets refused: {bad}")
    meditation_controller.enter(targets)
    return {"status": "entered", "meditation": meditation_controller.get_status()}


@app.post("/meditation/exit")
async def meditation_exit():
    meditation_controller.exit_meditation()
    return {"status": "exited", "meditation": meditation_controller.get_status()}


@app.get("/serenity")
async def serenity():
    return {**serenity_manager.get_report(), "meditation_active": meditation_controller.is_active()}


@app.post("/serenity/break")
async def serenity_break(body: dict = {}):
    reason = body.get("reason", "external break request")
    serenity_manager.break_serenity(reason)
    return {"status": "broken", "serenity": serenity_manager.get_report()}


@app.post("/serenity/record_recovery")
async def serenity_record(body: dict = {}):
    """Record a recovery event from gaia-doctor for serenity scoring."""
    category = body.get("category", "standard_recovery")
    detail = body.get("detail", "")
    serenity_manager.record_recovery(category, detail, meditation_controller.is_active())
    log.info("🪷 Recovery recorded: %s — %s", category, detail)
    return {"status": "recorded", "serenity": serenity_manager.get_report()}


@app.get("/drills")
async def drills(limit: int = 20):
    """Drill history — alias of /chaos/history for test plan compatibility."""
    return {"history": _drill_history[-limit:]}


@app.post("/serenity/reset")
async def serenity_reset():
    serenity_manager.reset_serenity()
    log.info("🪷 Serenity state RESET via API")
    return {"status": "reset", "serenity": serenity_manager.get_report()}


# ── Simon Says (2nzm.3): authority drills ─────────────────────────────────
_simon_state: dict = {"running": False, "last": None, "error": None}


@app.post("/simon/run")
async def simon_run(body: dict | None = None):
    """Start a Simon Says run in the background: {"drills": [...], "forgeries": [...]}.
    One run at a time; results land in /shared/simon_says/runs/."""
    if _simon_state["running"]:
        raise HTTPException(409, "a Simon Says run is already going")
    body = body or {}
    try:
        lock = drill_lock.acquire("simon")   # shared with the Serenity run
    except drill_lock.Busy as e:
        raise HTTPException(409, str(e))
    _simon_state.update(running=True, error=None)

    def _go():
        try:
            out = simon_says.run(body.get("drills") or None, body.get("forgeries"),
                                 log=lambda line: log.info("simon: %s", line), gears=body.get("gears"),
                                 reason=str(body.get("reason") or "manual")[:200])
            _simon_state["last"] = {"run": out["run"], "summary": out["summary"]}
        except BaseException as e:  # SystemExit from a missing operator id too
            _simon_state["error"] = f"{type(e).__name__}: {e}"
        finally:
            _simon_state["running"] = False
            lock.release()

    asyncio.get_running_loop().run_in_executor(None, _go)
    return {"status": "started"}


# ── Serenity run (hktt): the tiered gate ──────────────────────────────────
_serenity_state: dict = {"running": False, "last": None, "error": None}


@app.post("/serenity/run")
async def serenity_run_start(body: dict | None = None):
    """Start a Serenity run in the background: {"tiers": ["A","B"], "reason",
    "weights", "rebaseline"}. Refused unless SERENITY_RUN_ENABLED=1; one drill
    run at a time (the lock is shared with Simon Says)."""
    if not serenity_run.enabled():
        raise HTTPException(403, "Serenity runs are off (SERENITY_RUN_ENABLED=0)")
    body = body or {}
    tiers = body.get("tiers") or list(serenity_run.TIERS)
    if not isinstance(tiers, list) or not set(tiers) <= set(serenity_run.TIERS):
        raise HTTPException(400, f"tiers must be a subset of {list(serenity_run.TIERS)}")
    rid = serenity_run.run_id()
    try:
        lock = drill_lock.acquire("serenity", rid)
    except drill_lock.Busy as e:
        raise HTTPException(409, str(e))
    _serenity_state.update(running=True, error=None)

    def _go():
        try:
            out = serenity_run.run(tiers, str(body.get("reason") or "manual"),
                                   str(body.get("weights") or ""), bool(body.get("rebaseline")), rid=rid)
            _serenity_state["last"] = {k: out.get(k) for k in ("id", "passed", "failed", "reason")}
        except BaseException as e:
            _serenity_state["error"] = f"{type(e).__name__}: {e}"
        finally:
            _serenity_state["running"] = False
            lock.release()

    asyncio.get_running_loop().run_in_executor(None, _go)
    return {"status": "started", "id": rid}


@app.get("/serenity/run/status")
async def serenity_run_status():
    return {**_serenity_state, "enabled": serenity_run.enabled(), "lock": drill_lock.holder()}


@app.get("/serenity/runs")
async def serenity_runs(limit: int = 10):
    return {"runs": serenity_run.recent(max(1, min(limit, 100)))}


@app.get("/simon/status")
async def simon_status():
    return _simon_state
