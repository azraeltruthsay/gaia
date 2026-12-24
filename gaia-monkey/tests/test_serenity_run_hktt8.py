"""hktt.8/.10: the Serenity run: tiers, baselines, record, gate, flag."""
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from gaia_monkey import drill_lock, main, meditation_controller as mc, serenity_manager as sm, serenity_run as sr


def _suite(name, passes, total, error=None):
    r = {"suite": name, "passes": passes, "failures": total - passes, "total": total}
    if error:
        r = {"suite": name, "passed": False, "error": error}
    return r


def test_first_run_on_weights_records_the_baseline(shared):
    out = sr.judge_suites([_suite("persona", 8, 10)], "lineage-abc", "r1")
    assert out["persona"]["passed"] and out["persona"]["why"] == "baseline recorded"
    assert json.loads((shared / "serenity" / "baselines" / "lineage-abc.json").read_text())["persona"]["rate"] == 0.8


def test_a_drop_below_the_baseline_fails(shared):
    sr.judge_suites([_suite("persona", 9, 10)], "w", "r1")
    assert sr.judge_suites([_suite("persona", 8, 10)], "w", "r2", tolerance=0.1)["persona"]["passed"]
    assert not sr.judge_suites([_suite("persona", 7, 10)], "w", "r3", tolerance=0.1)["persona"]["passed"]


def test_baselines_are_per_weights(shared):
    sr.judge_suites([_suite("format", 10, 10)], "old", "r1")
    out = sr.judge_suites([_suite("format", 5, 10)], "new", "r2")
    assert out["format"]["passed"] and out["format"]["baseline"] == 0.5


def test_a_suite_that_did_not_run_fails(shared):
    out = sr.judge_suites([_suite("factuality", 0, 0, error="promptfoo not found in PATH")], "w", "r1")
    assert not out["factuality"]["passed"]


def test_weights_key_is_safe():
    assert sr.weights_key("lineage-../../etc") == "lineage-.._.._etc"


def _tiers(monkeypatch, a=True, b=True):
    monkeypatch.setattr(sr, "tier_a", lambda key, rid, rebaseline=False: {"passed": a, "probes": {"voice": {"passed": a}}, "suites": {}})
    monkeypatch.setattr(sr, "tier_b", lambda: {"passed": b, "drills": [{"service": "gaia-core-candidate", "passed": b}]})


def test_a_passing_run_makes_her_serene(shared, monkeypatch):
    _tiers(monkeypatch)
    rec = sr.run(reason="weekly", rid="20261223-010000")
    assert rec["passed"] and rec["complete"] and not rec["failed"]
    assert (shared / "serenity" / "runs" / "20261223-010000.json").exists()
    assert sm.is_serene()
    assert json.loads((shared / "doctor" / "serenity.json").read_text())["serene"] is True


def test_a_failed_tier_fails_the_run(shared, monkeypatch):
    _tiers(monkeypatch, b=False)
    rec = sr.run(rid="20261223-020000")
    assert not rec["passed"] and rec["failed"] == ["B/gaia-core-candidate"]
    assert not sm.is_serene()


def test_a_partial_run_is_recorded_but_never_serene(shared, monkeypatch):
    _tiers(monkeypatch)
    rec = sr.run(tiers=["A"], rid="20261223-030000")
    assert not rec["complete"] and not rec["passed"] and not sm.is_serene()


def test_a_crashing_tier_is_a_failure(shared, monkeypatch):
    _tiers(monkeypatch)
    monkeypatch.setattr(sr, "tier_a", lambda *a, **k: 1 / 0)
    rec = sr.run(rid="20261223-040000")
    assert not rec["passed"] and rec["failed"][0].startswith("A: ZeroDivisionError")


def _restart_env(monkeypatch, doctor_sees=True, comes_back=True, probe_ok=True):
    calls, flags = [], []
    state = {"stopped": False}
    monkeypatch.setattr(sr.subprocess, "run", lambda cmd, **k: (calls.append(cmd), state.update(stopped=cmd[1] == "stop"),
                                                                 SimpleNamespace(returncode=0, stderr=""))[-1])
    monkeypatch.setattr(sr, "_healthy", lambda url: not state["stopped"] or comes_back and len(calls) >= 1 and bool(flags))
    monkeypatch.setattr(sr, "_doctor_sees_down", lambda name: flags.append(mc.targets()) or doctor_sees)
    monkeypatch.setattr(sr.cognitive_validator, "validate",
                        lambda url, max_s=None: {"passed": probe_ok, "reasons": [] if probe_ok else ["wrong answer"]})
    monkeypatch.setenv("SERENITY_DETECT_TIMEOUT", "0.05")
    monkeypatch.setenv("SERENITY_RECOVER_TIMEOUT", "0.05")
    return calls, flags


def test_restart_drill_times_the_doctor(shared, monkeypatch):
    calls, flags = _restart_env(monkeypatch)
    out = sr.restart_drill("gaia-core-candidate", sleep_step=0.001)
    assert out["passed"], out
    assert out["detect_s"] is not None and out["doctor_recovered"] and out["probe"]["passed"]
    assert flags[0] == ["gaia-core-candidate"]       # meditation scoped to the drilled container
    assert not mc.is_active()                        # and over when the drill is
    assert calls[0] == ["docker", "stop", "gaia-core-candidate"]


def test_restart_drill_fails_when_the_doctor_never_notices(shared, monkeypatch):
    _restart_env(monkeypatch, doctor_sees=False)
    out = sr.restart_drill("gaia-mcp-candidate", sleep_step=0.001)
    assert not out["passed"] and "didn't notice" in out["why"] and not mc.is_active()


def test_restart_drill_fails_on_a_wrong_answer(shared, monkeypatch):
    _restart_env(monkeypatch, probe_ok=False)
    out = sr.restart_drill("gaia-core-candidate", sleep_step=0.001)
    assert not out["passed"] and "probe failed" in out["why"]


def test_tier_b_drills_candidates_only(shared, monkeypatch):
    monkeypatch.setenv("SERENITY_TIER_B_TARGETS", "gaia-core")
    monkeypatch.setattr(sr, "_maintenance", lambda: False)
    monkeypatch.setattr(sr, "restart_drill", lambda n: pytest.fail("drilled production"))
    out = sr.tier_b()
    assert not out["passed"] and out["drills"][0]["why"] == "not a known candidate"


def test_tier_b_refuses_in_maintenance(shared, monkeypatch):
    monkeypatch.setattr(sr, "_maintenance", lambda: True)
    assert not sr.tier_b()["passed"]


def test_route_is_off_by_default(shared):
    r = TestClient(main.app).post("/serenity/run", json={})
    assert r.status_code == 403


def test_route_refuses_while_simon_runs(shared, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    h = drill_lock.acquire("simon")
    try:
        assert TestClient(main.app).post("/serenity/run", json={}).status_code == 409
    finally:
        h.release()


def test_route_rejects_unknown_tiers(shared, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    assert TestClient(main.app).post("/serenity/run", json={"tiers": ["C"]}).status_code == 400


def test_route_runs_and_releases_the_lock(shared, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    _tiers(monkeypatch)
    c = TestClient(main.app)
    r = c.post("/serenity/run", json={"reason": "test"})
    assert r.status_code == 200
    for _ in range(100):
        if not c.get("/serenity/run/status").json()["running"]:
            break
        time.sleep(0.02)
    st = c.get("/serenity/run/status").json()
    assert st["last"]["passed"] and st["lock"] is None
    assert c.get("/serenity/runs").json()["runs"][0]["id"] == r.json()["id"]
