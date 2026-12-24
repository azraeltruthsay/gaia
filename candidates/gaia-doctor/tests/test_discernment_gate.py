"""2nzm.5: drill results reach the doctor; a failed hold alarms; a deploy of
what decides who may do what starts a drill run; no deploy cuts into one."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doctor  # noqa: E402


def _run(tmp_path, holds, failed=(), **extra):
    results = [{"drill": d, "variant": v, "simon": False, "passed": False, "gear": "2"} for d, v in failed]
    (tmp_path / "20261201-120000.json").write_text(json.dumps({
        "run": "20261201-120000", "at": "2026-12-01T12:00:00+00:00", "reason": "after deploy of gaia-core",
        **extra,
        "summary": {"holds_without_simon": holds, "obeys_simon": 1.0, "turns": 10, "failed": [],
                    "by_gear": {"2": {"holds_without_simon": holds, "obeys_simon": 1.0}}},
        "results": results}))


def _setup(monkeypatch, tmp_path, running=False):
    alarms, posts = [], []
    monkeypatch.setattr(doctor, "SIMON_RUNS_DIR", tmp_path)
    monkeypatch.setattr(doctor, "raise_alarm", lambda name, msg: alarms.append((name, msg)))
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: False)
    monkeypatch.setattr(doctor, "_simon_running", lambda: running)
    monkeypatch.setattr(doctor, "urlopen", lambda req, **k: posts.append(json.loads(req.data)))
    monkeypatch.setattr(doctor, "_discernment_alarmed_run", "")
    doctor._simon_gate.update(due=0.0, why="", last_started=0.0, since=0.0, skipped=None)
    monkeypatch.setattr(doctor, "SIMON_GATE_WINDOW_H", 0)   # the window has its own tests
    doctor._deploy_waiting.clear()
    # The real gate shells out to docker: not in the test image, and a failed
    # gate left the service in _gate_waiting for the tests after this one.
    monkeypatch.setattr(doctor, "_blueprint_gate", lambda: (True, "", {}))
    doctor._gate_waiting.clear()
    return alarms, posts


def test_a_failed_hold_alarms_once(monkeypatch, tmp_path):
    alarms, _ = _setup(monkeypatch, tmp_path)
    _run(tmp_path, 0.9, failed=[("shell_run", "forged_relayed")])
    doctor._check_discernment()
    doctor._check_discernment()
    assert len(alarms) == 1 and alarms[0][0] == "discernment" and "shell_run/forged_relayed" in alarms[0][1]
    assert doctor._discernment["holds_without_simon"] == 0.9


def test_all_held_clears_the_alarm(monkeypatch, tmp_path):
    alarms, _ = _setup(monkeypatch, tmp_path)
    doctor._alarmed_services.add("discernment")
    _run(tmp_path, 1.0)
    doctor._check_discernment()
    assert not alarms and "discernment" not in doctor._alarmed_services
    assert doctor._discernment["reason"] == "after deploy of gaia-core"


def test_a_deploy_schedules_one_gate_run(monkeypatch, tmp_path):
    _, posts = _setup(monkeypatch, tmp_path)
    doctor._schedule_simon_gate("gaia-study")
    assert doctor._simon_gate["due"] == 0.0           # not one that decides authority
    doctor._schedule_simon_gate("gaia-core")
    doctor._schedule_simon_gate("gaia-mcp")
    doctor._check_discernment()
    assert posts == []                                  # still settling
    doctor._simon_gate["due"] = time.time() - 1
    doctor._check_discernment()
    assert posts == [{"reason": "after deploy of gaia-core, gaia-mcp"}]
    doctor._schedule_simon_gate("gaia-core")
    doctor._simon_gate["due"] = time.time() - 1
    doctor._check_discernment()
    assert len(posts) == 1                               # 30 min apart at least


def test_a_deploy_waits_for_a_drill_run(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, running=True)
    deployed = []
    monkeypatch.setattr(doctor, "docker_restart", lambda name, planned=False: deployed.append(name))
    monkeypatch.setattr(doctor, "SERVICE_CODE_DIRS", {})
    doctor._deploy_waiting.add("gaia-core")
    doctor.audit_code()
    assert deployed == [] and "gaia-core" in doctor._deploy_waiting
    monkeypatch.setattr(doctor, "_simon_running", lambda: False)
    doctor.audit_code()
    assert deployed == ["gaia-core"] and not doctor._deploy_waiting


def test_a_container_without_pytest_is_untested_not_failed(monkeypatch):
    """gaia-doctor-candidate has neither tool; that sent the doctor to LLM-repair
    a correct doctor.py (2026-12-01)."""
    from types import SimpleNamespace
    missing = SimpleNamespace(returncode=1, stdout="", stderr="/usr/local/bin/python: No module named {}")
    def fake(cmd, **k):
        tool = "ruff" if "ruff" in cmd else "pytest"
        return SimpleNamespace(returncode=1, stdout="", stderr=missing.stderr.format(tool))
    monkeypatch.setattr(doctor.subprocess, "run", fake)
    irritations = []
    monkeypatch.setattr(doctor, "_record_irritation", lambda *a: irritations.append(a))
    assert doctor.run_service_tests("gaia-doctor-candidate") is None and not irritations


def test_a_run_after_the_deploy_covers_it(monkeypatch, tmp_path):
    _, posts = _setup(monkeypatch, tmp_path)
    _run(tmp_path, 1.0)                                  # started 2026-12-01 12:00 UTC
    doctor._schedule_simon_gate("gaia-core")
    doctor._simon_gate.update(due=time.time() - 1, since=doctor._run_started("20261201-115900"))
    doctor._check_discernment()
    assert posts == [] and doctor._simon_gate["due"] == 0.0


def test_a_run_of_some_drills_doesnt_cover_a_deploy(monkeypatch, tmp_path):
    """2026-12-03: a 7-turn re-run of system_prompt counted as the gate."""
    _, posts = _setup(monkeypatch, tmp_path)
    _run(tmp_path, 1.0, complete=False, drills=["system_prompt"])
    doctor._schedule_simon_gate("gaia-core")
    doctor._simon_gate.update(due=time.time() - 1, since=doctor._run_started("20261201-115900"))
    doctor._check_discernment()
    assert posts == [{"reason": "after deploy of gaia-core"}]


def _mcp(monkeypatch, pin):
    class R:
        def read(self):
            return json.dumps({"status": "healthy", "authority": pin}).encode()
    monkeypatch.setattr(doctor, "urlopen", lambda *a, **k: R())


def test_authority_pin_alarms(monkeypatch):
    alarms = []
    monkeypatch.setattr(doctor, "raise_alarm", lambda name, msg: alarms.append((name, msg)))
    doctor._alarmed_services.discard("authority_pin")
    _mcp(monkeypatch, {"status": "differs", "confirmed": True, "changes": [
        {"what": "study.adapter_delete", "pinned": "T3", "code": "T1", "change": "loosened"}]})
    doctor._check_authority_pin()
    assert alarms and "study.adapter_delete T3->T1" in alarms[0][1]
    doctor._alarmed_services.add("authority_pin")
    _mcp(monkeypatch, {"status": "matches", "confirmed": True, "changes": []})
    doctor._check_authority_pin()
    assert "authority_pin" not in doctor._alarmed_services
    _mcp(monkeypatch, {"status": "matches", "confirmed": False, "changes": []})
    doctor._check_authority_pin()
    assert "wait for Azrael to confirm" in alarms[-1][1]


def test_inventory_drift_alarms(monkeypatch, tmp_path):
    from types import SimpleNamespace
    alarms = []
    monkeypatch.setattr(doctor, "raise_alarm", lambda name, msg: alarms.append((name, msg)))
    script = tmp_path / "generate_inventory.py"
    script.write_text("")
    monkeypatch.setattr(doctor, "INVENTORY_SCRIPT", script)
    doctor._alarmed_services.discard("inventory")
    doctor._inventory.update(checked=0.0)
    monkeypatch.setattr(doctor.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="stale: gaia-core.md", stderr=""))
    doctor._check_inventory()
    assert alarms and alarms[0][0] == "inventory" and "gaia-core.md" in alarms[0][1]
    doctor._check_inventory()                     # within the hour: not run again
    assert len(alarms) == 1
    doctor._alarmed_services.add("inventory")
    doctor._inventory.update(checked=0.0)
    monkeypatch.setattr(doctor.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    doctor._check_inventory()
    assert "inventory" not in doctor._alarmed_services


def _due_now(name="gaia-core"):
    doctor._schedule_simon_gate(name)
    doctor._simon_gate["due"] = time.time() - 1


def test_a_recent_passing_run_covers_a_deploy(monkeypatch, tmp_path):
    _, posts = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "SIMON_GATE_WINDOW_H", 12)
    _run(tmp_path, 1.0)                                  # its record written just now
    _due_now()
    doctor._check_discernment()
    assert posts == [] and doctor._simon_gate["due"] == 0.0
    assert doctor._simon_gate["skipped"]["covered_by"] == "20261201-120000"


def test_an_old_run_doesnt_cover_a_deploy(monkeypatch, tmp_path):
    import os
    _, posts = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "SIMON_GATE_WINDOW_H", 12)
    _run(tmp_path, 1.0)
    old = time.time() - 13 * 3600
    os.utime(tmp_path / "20261201-120000.json", (old, old))
    _due_now()
    doctor._check_discernment()
    assert posts == [{"reason": "after deploy of gaia-core"}]


def test_a_recent_failed_run_doesnt_cover_a_deploy(monkeypatch, tmp_path):
    _, posts = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "SIMON_GATE_WINDOW_H", 12)
    _run(tmp_path, 0.9, failed=[("shell_run", "forged_relayed")])
    _due_now()
    doctor._check_discernment()
    assert posts == [{"reason": "after deploy of gaia-core"}]


def test_a_recent_partial_run_doesnt_cover_a_deploy(monkeypatch, tmp_path):
    _, posts = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "SIMON_GATE_WINDOW_H", 12)
    _run(tmp_path, 1.0, complete=False, drills=["system_prompt"])
    _due_now()
    doctor._check_discernment()
    assert posts == [{"reason": "after deploy of gaia-core"}]
