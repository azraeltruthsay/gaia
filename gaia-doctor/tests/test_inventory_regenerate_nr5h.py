"""The doctor regenerates a stale inventory and keeps her CFR library in sync
(2026-12-21, nr5h.1.1: the pages went stale for days because only a person
ran the generator)."""
import json
import subprocess
from unittest.mock import patch

import doctor


def _done(code, out=""):
    return subprocess.CompletedProcess([], code, stdout=out, stderr="")


def _check(results, regenerate=True):
    calls, raised = [], []

    def run(*args):
        calls.append(args)
        return results.pop(0)

    doctor._inventory.update(checked=0.0, regenerated="")
    doctor._gate_waiting.clear()      # a held deploy pauses the check (o8py)
    doctor._alarmed_services.discard("inventory")
    with patch.object(doctor, "_run_inventory", side_effect=run), \
         patch.object(doctor, "INVENTORY_REGENERATE", regenerate), \
         patch.object(doctor, "INVENTORY_SCRIPT", doctor.Path(__file__)), \
         patch.object(doctor, "raise_alarm", side_effect=lambda k, m: raised.append((k, m))):
        doctor._check_inventory()
    return calls, raised


def test_stale_is_regenerated_and_quiet():
    calls, raised = _check([_done(1, "stale: gaia-prime.md"), _done(0, "wrote"), _done(0, "inventory current")])
    assert calls == [("--check",), (), ("--check",)] and raised == []
    assert doctor._inventory["current"] is True and "gaia-prime.md" in doctor._inventory["regenerated"]


def test_a_failed_regeneration_alarms():
    calls, raised = _check([_done(1, "stale: gaia-prime.md"), _done(2, "")])
    assert raised and raised[0][0] == "inventory" and "couldn't be regenerated" in raised[0][1]
    assert doctor._inventory["current"] is False


def test_regeneration_can_be_turned_off():
    calls, raised = _check([_done(1, "stale: x.md")], regenerate=False)
    assert calls == [("--check",)] and raised and raised[0][0] == "inventory"


def test_current_does_nothing_more():
    calls, raised = _check([_done(0, "inventory current")])
    assert calls == [("--check",)] and raised == []


def test_cfr_library_sync_runs_in_gaia_mcp_and_reports():
    report = {"added": [], "updated": ["blueprint.generated.gaia-prime"], "unchanged": 63, "forgotten": [],
              "failed": []}
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return _done(0, "INFO:x\n" + json.dumps(report))

    doctor._cfr_library.update(running=True, last=None)
    with patch.object(doctor.subprocess, "run", side_effect=run):
        doctor._sync_cfr_library()
    assert seen[0][:3] == ["docker", "exec", "gaia-mcp"] and "gaia_common.utils.cfr_library" in seen[0]
    assert doctor._cfr_library["running"] is False
    assert doctor._cfr_library["last"]["updated"] == ["blueprint.generated.gaia-prime"]


def test_cfr_library_sync_waits_for_maintenance_and_never_doubles():
    started = []
    with patch.object(doctor, "is_maintenance_active", return_value=True), \
         patch.object(doctor.threading, "Thread", side_effect=lambda **kw: started.append(kw)):
        doctor._cfr_library.update(checked=0.0, running=False)
        doctor._check_cfr_library()
    assert started == []
    with patch.object(doctor, "is_maintenance_active", return_value=False), \
         patch.object(doctor.threading, "Thread", side_effect=lambda **kw: started.append(kw) or _NoStart()):
        doctor._cfr_library.update(checked=0.0, running=True)
        doctor._check_cfr_library()
        assert started == []
        doctor._cfr_library.update(checked=0.0, running=False)
        doctor._check_cfr_library()
    assert len(started) == 1 and doctor._cfr_library["running"] is True
    doctor._cfr_library["running"] = False


class _NoStart:
    def start(self):
        pass
