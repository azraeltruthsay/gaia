"""hktt / hktt.5: Serene comes from the last Serenity run; the file matches the API."""
import json
import time

from gaia_monkey import serenity_manager as sm


def _run(shared, rid, passed, finished, complete=True):
    d = shared / "serenity" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{rid}.json").write_text(json.dumps({"id": rid, "passed": passed, "complete": complete,
                                               "finished_at": finished, "failed": [] if passed else ["A/probe/voice"]}))


def _file(shared):
    return json.loads((shared / "doctor" / "serenity.json").read_text())


def test_every_recovery_is_persisted(shared):
    for _ in range(3):
        sm.record_recovery("service_recovery", "drill", meditation_active=True)
        assert _file(shared)["score"] == sm.get_report()["score"]
    sm.record_recovery("cognitive_validation", "drill", meditation_active=True)
    assert _file(shared)["score"] == sm.get_report()["score"] == 3.5


def test_score_alone_never_makes_her_serene(shared):
    for _ in range(10):
        sm.record_recovery("vital_recovery", meditation_active=True)
    assert not sm.is_serene() and not _file(shared)["serene"]


def test_no_run_is_not_serene(shared):
    assert sm.gate()["serene"] is False


def test_a_recent_passing_run_is_serene(shared):
    _run(shared, "20261220-000000", True, time.time() - 3600)
    g = sm.gate()
    assert g["serene"] and g["valid_until"] > time.time()


def test_a_passing_run_expires_after_168h(shared):
    _run(shared, "20261201-000000", True, time.time() - 169 * 3600)
    assert not sm.gate()["serene"]


def test_the_newest_run_decides(shared):
    _run(shared, "20261219-000000", True, time.time() - 7200)
    _run(shared, "20261220-000000", False, time.time() - 3600)
    assert not sm.gate()["serene"]


def test_a_break_after_the_run_ends_serenity_until_the_next(shared):
    _run(shared, "20261219-000000", True, time.time() - 7200)
    sm.break_serenity("Vital service gaia-core went DOWN")
    assert not sm.is_serene() and _file(shared)["broken_reason"].startswith("Vital")
    _run(shared, "20261220-000000", True, time.time() + 1)
    assert sm.is_serene()


def test_refresh_writes_a_new_run_into_the_file(shared):
    sm.refresh()
    assert _file(shared)["serene"] is False
    _run(shared, "20261220-000000", True, time.time())
    sm.refresh()
    f = _file(shared)
    assert f["serene"] is True and f["valid_until"]


def test_recovery_outside_meditation_counts_nothing(shared):
    sm.record_recovery("vital_recovery", meditation_active=False)
    assert sm.get_report()["score"] == 0.0
