"""The doctor's deploys wait on the blueprint gate (o8py, Azrael 2026-12-21):
a production deploy is held while the change makes the blueprints
inaccurate, and a self-deploy that fails it is rolled back before restart."""
import json
import subprocess
from unittest.mock import patch

import pytest

import doctor


@pytest.fixture(autouse=True)
def _gate_present(monkeypatch):
    monkeypatch.setattr(doctor, "BLUEPRINT_GATE_SCRIPT", doctor.Path(__file__))
    monkeypatch.setattr(doctor, "BLUEPRINT_GATE", True)


def _gate_says(ok, blocked=(), written=False, pages=()):
    out = json.dumps({"ok": ok, "blocked": list(blocked), "new_other": [], "changed_pages": list(pages),
                      "written": written})
    return lambda *a, **k: subprocess.CompletedProcess([], 0 if ok else 1, stdout=out, stderr="")


def _reset():
    doctor._gate_waiting.clear()
    doctor._gate_state.update(last=None, retry_at=0.0)
    doctor._alarmed_services.discard("blueprint_gate")


def test_a_passing_gate_deploys_and_refreshes_her_library():
    _reset()
    restarted, raised = [], []
    doctor._cfr_library["checked"] = 123.0
    with patch.object(doctor.subprocess, "run", side_effect=_gate_says(True, written=True, pages=["a.md"])), \
         patch.object(doctor, "docker_restart", side_effect=lambda n, planned=False: restarted.append(n)), \
         patch.object(doctor, "_schedule_simon_gate"), \
         patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append(k)):
        doctor._gated_deploy("gaia-core")
    assert restarted == ["gaia-core"] and raised == [] and doctor._cfr_library["checked"] == 0.0
    assert doctor._gate_state["last"]["written"] == ["a.md"]


def test_a_blocked_gate_holds_the_deploy_and_alarms_until_it_passes():
    _reset()
    restarted, raised = [], []
    common = [patch.object(doctor, "docker_restart", side_effect=lambda n, planned=False: restarted.append(n)),
              patch.object(doctor, "_schedule_simon_gate"), patch.object(doctor, "_simon_running", return_value=False),
              patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append((k, m)))]
    for c in common:
        c.start()
    try:
        with patch.object(doctor.subprocess, "run",
                          side_effect=_gate_says(False, ["Calls to routes that don't exist: a -> b `/gone`"])):
            doctor._gated_deploy("gaia-core")
        assert restarted == [] and doctor._gate_waiting == {"gaia-core"}
        assert raised[0][0] == "blueprint_gate" and "/gone" in raised[0][1]
        with patch.object(doctor.subprocess, "run", side_effect=_gate_says(True)):
            doctor._retry_gated_deploys()
        assert restarted == ["gaia-core"] and not doctor._gate_waiting
        assert "blueprint_gate" not in doctor._alarmed_services
    finally:
        for c in common:
            c.stop()


def test_a_gate_that_cannot_run_deploys_nothing():
    _reset()
    with patch.object(doctor.subprocess, "run", side_effect=OSError("no python")), \
         patch.object(doctor, "docker_restart") as restart, patch.object(doctor, "raise_alarm"):
        doctor._gated_deploy("gaia-core")
    assert not restart.called and "couldn't run" in doctor._gate_state["last"]["blocked"][0]


def test_hourly_regeneration_waits_while_a_deploy_is_held():
    _reset()
    doctor._gate_waiting.add("gaia-core")
    doctor._inventory["checked"] = 0.0
    with patch.object(doctor, "_run_inventory") as run:
        doctor._check_inventory()
    assert not run.called and doctor._inventory["checked"] == 0.0
    _reset()


def test_a_self_deploy_that_fails_the_gate_is_rolled_back_before_restart(tmp_path):
    calls, written = [], {}

    def orch(path, payload=None, timeout=0):
        calls.append((path, payload))
        return {"sha": "abc123"} if path == "/candidate/snapshot" else {"ok": True, "promoted": ["x"]}

    manifest = {"id": "m1", "services": ["core"], "promote_files": ["candidates/gaia-core/gaia_core/x.py"],
                "change_summary": "s", "requested_by": "codemind"}
    with patch.object(doctor, "_orch_json", side_effect=orch), \
         patch.object(doctor, "_manifest_write", side_effect=lambda p, m, status=None, **k: written.update(
             status=status, **k)), \
         patch.object(doctor, "_manifest_archive"), patch.object(doctor, "record_drift_alert"), \
         patch.object(doctor, "_blueprint_gate", return_value=(False, "References that lead nowhere: d.md: x.py",
                                                               {"blocked": ["d.md: x.py"]})), \
         patch.object(doctor, "docker_restart") as restart:
        doctor._execute_self_deploy(tmp_path / "m1.json", manifest)
    paths = [c[0] for c in calls]
    assert paths == ["/candidate/snapshot", "/deploy/promote", "/deploy/rollback"]
    assert calls[-1][1] == {"sha": "abc123", "services": ["core"], "scope": "production"}
    assert not restart.called and written["status"] == "rolled_back"
    assert written["result"]["reason"].startswith("blueprint gate:")
