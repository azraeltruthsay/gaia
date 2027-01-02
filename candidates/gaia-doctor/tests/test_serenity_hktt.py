"""hktt: the doctor's side of the Serenity gate.

.2 meditation relaxes checks for drilled containers only, and expires;
.3 a planned deploy gets its own grace; .8 Serene approves nothing in
sovereign_promote; .9 runs scheduled weekly / on weights / on flag-ledger
change behind SERENITY_RUN_ENABLED, alarm "serenity", /status serenity_gate."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doctor  # noqa: E402


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    return tmp_path


def _flag(shared, **data):
    (shared / "doctor").mkdir(exist_ok=True)
    (shared / "doctor" / "defensive_meditation.json").write_text(json.dumps(data))


# ── .2 ─────────────────────────────────────────────────────────────────────

def test_meditation_is_scoped_to_its_targets(shared):
    _flag(shared, active=True, started=time.time(), max_duration=1800, targets=["gaia-core-candidate"])
    assert doctor._is_meditation_active("gaia-core-candidate")
    assert not doctor._is_meditation_active("gaia-core")        # production keeps every check
    assert doctor._is_meditation_active()                        # but it is on


def test_an_untargeted_flag_relaxes_nothing(shared):
    _flag(shared, active=True)                                   # an older monkey's flag
    assert not doctor._is_meditation_active("gaia-core")


def test_an_expired_flag_is_off(shared):
    _flag(shared, active=True, started=time.time() - 4000, max_duration=1800, targets=["gaia-core-candidate"])
    assert not doctor._is_meditation_active("gaia-core-candidate") and not doctor._is_meditation_active()


def test_no_flag_is_off(shared):
    assert not doctor._is_meditation_active() and not doctor._is_meditation_active("gaia-core")


def test_restart_limit_holds_for_production_during_a_candidate_drill(shared, monkeypatch):
    _flag(shared, active=True, started=time.time(), max_duration=1800, targets=["gaia-core-candidate"])
    alarms = []
    monkeypatch.setattr(doctor, "DRY_RUN", False)
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: False)
    monkeypatch.setattr(doctor, "raise_alarm", lambda n, m: alarms.append(n))
    monkeypatch.setattr(doctor, "urlopen", lambda *a, **k: None)
    monkeypatch.setattr(doctor.subprocess, "run",
                        lambda cmd, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    now = time.monotonic()
    doctor._restart_history["gaia-core"] = [now - 30] * doctor.PROD_RESTART_MAX
    doctor._alarmed_services.discard("gaia-core")
    assert not doctor.docker_restart("gaia-core") and alarms == ["gaia-core"]


# ── .3 ─────────────────────────────────────────────────────────────────────

def test_a_deploy_opens_its_own_grace(monkeypatch):
    monkeypatch.setattr(doctor, "DRY_RUN", False)
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: False)
    monkeypatch.setattr(doctor, "_is_meditation_active", lambda name=None: False)
    monkeypatch.setattr(doctor, "run_structural_audit", lambda name: True)
    monkeypatch.setattr(doctor, "_verify_recovery", lambda name, url: None)
    monkeypatch.setattr(doctor.subprocess, "run",
                        lambda cmd, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    doctor._planned_restart_at.pop("gaia-core", None)
    assert not doctor._in_planned_restart("gaia-core")
    assert doctor.docker_restart("gaia-core", planned=True)
    assert doctor._in_planned_restart("gaia-core")
    doctor._planned_restart_at["gaia-core"] = time.monotonic() - doctor.PLANNED_RESTART_GRACE - 1
    assert not doctor._in_planned_restart("gaia-core")


def test_a_crash_restart_opens_no_deploy_grace(monkeypatch):
    monkeypatch.setattr(doctor, "DRY_RUN", False)
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: False)
    monkeypatch.setattr(doctor, "_is_meditation_active", lambda name=None: False)
    monkeypatch.setattr(doctor, "run_structural_audit", lambda name: True)
    monkeypatch.setattr(doctor, "_verify_recovery", lambda name, url: None)
    monkeypatch.setattr(doctor.subprocess, "run",
                        lambda cmd, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    doctor._planned_restart_at.pop("gaia-web", None)
    doctor._restart_history["gaia-web"] = []
    doctor._last_restart["gaia-web"] = 0
    assert doctor.docker_restart("gaia-web")
    assert not doctor._in_planned_restart("gaia-web")


# ── .8 (sovereign_promote) ─────────────────────────────────────────────────

class _Resp:
    status = 200

    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def promote(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "gaia-web").mkdir(parents=True)
    (root / "candidates" / "gaia-web").mkdir(parents=True)
    (root / "gaia-web" / "x.py").write_text("A = 1\n")
    (root / "candidates" / "gaia-web" / "x.py").write_text("A = 2\n")
    monkeypatch.setattr(doctor, "GAIA_PROJECT_ROOT", root)
    monkeypatch.setattr(doctor, "DRY_RUN", False)
    monkeypatch.setattr(doctor, "_get_serenity_report", lambda: {"serene": True})
    monkeypatch.setattr(doctor, "docker_restart", lambda *a, **k: True)
    monkeypatch.setattr(doctor, "check_health", lambda *a: True)
    monkeypatch.setattr(doctor.time, "sleep", lambda s: None)
    calls = []
    return calls


def test_serene_does_not_skip_the_review(promote, monkeypatch):
    def fake(req, timeout):
        promote.append(req.full_url)
        return _Resp({"approved": False, "reason": "no"})
    monkeypatch.setattr(doctor, "urlopen", fake)
    assert doctor.sovereign_promote([{"file": "gaia-web/x.py"}]) is False
    assert promote == ["http://gaia-core:6415/api/doctor/review"]


def test_an_approved_review_goes_on_to_write(promote, monkeypatch):
    def fake(req, timeout):
        promote.append(req.full_url)
        if req.full_url.endswith("/review"):
            return _Resp({"approved": True})
        return _Resp({"status": "repaired"})
    monkeypatch.setattr(doctor, "urlopen", fake)
    assert doctor.sovereign_promote([{"file": "gaia-web/x.py"}]) is True
    assert promote[-1].endswith("/api/repair/structural")


# ── .9 ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def gate(tmp_path, monkeypatch):
    runs = tmp_path / "serenity" / "runs"
    runs.mkdir(parents=True)
    lineage, ledger = tmp_path / "LINEAGE.json", tmp_path / "FLAGS.md"
    lineage.write_text('{"core": 1}')
    ledger.write_text("# flags v1")
    monkeypatch.setattr(doctor, "SERENITY_RUNS_DIR", runs)
    monkeypatch.setattr(doctor, "SERENITY_GATE_STATE", tmp_path / "doctor" / "serenity_gate.json")
    monkeypatch.setattr(doctor, "SERENITY_LINEAGE_PATH", lineage)
    monkeypatch.setattr(doctor, "SERENITY_FLAG_LEDGER", ledger)
    monkeypatch.setattr(doctor, "SERENITY_CHANGE_DELAY", 0)
    monkeypatch.setattr(doctor, "DRY_RUN", False)
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: False)
    monkeypatch.setattr(doctor, "_monkey_busy", lambda: False)
    monkeypatch.setattr(doctor, "_get_serenity_report", lambda: {})
    monkeypatch.setattr(doctor, "_serenity_gate", {"due": 0.0, "why": "", "last_started": 0.0, "alarmed_run": "",
                                                    "weights": None, "flags": None, "loaded": False, "report": {}})
    alarms, posts = [], []
    monkeypatch.setattr(doctor, "raise_alarm", lambda n, m: alarms.append((n, m)))

    def fake(req, timeout):
        posts.append(json.loads(req.data))
        return _Resp({"status": "started"})
    monkeypatch.setattr(doctor, "urlopen", fake)
    return SimpleNamespace(runs=runs, lineage=lineage, ledger=ledger, alarms=alarms, posts=posts)


def _run(g, rid, passed, age_h=1.0):
    t = time.time() - age_h * 3600
    (g.runs / f"{rid}.json").write_text(json.dumps({"id": rid, "passed": passed, "complete": True,
                                                    "started_at": t - 60, "finished_at": t,
                                                    "failed": [] if passed else ["A/probe/voice"]}))


def test_off_by_default_only_reports(gate, monkeypatch):
    monkeypatch.delenv("SERENITY_RUN_ENABLED", raising=False)
    doctor._check_serenity_gate()
    assert not gate.posts
    rep = doctor._build_status()["serenity_gate"]
    assert rep["enabled"] is False and rep["serene"] is False


def test_weekly_run_when_none_is_recent(gate, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    _run(gate, "20261210-000000", True, age_h=200)
    doctor._check_serenity_gate()
    assert gate.posts and "weekly" in gate.posts[0]["reason"]
    assert gate.posts[0]["weights"].startswith("lineage-")


def test_no_run_while_a_recent_one_passed(gate, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    _run(gate, "20261222-000000", True)
    doctor._check_serenity_gate()
    assert not gate.posts and doctor._serenity_gate["report"]["serene"]


@pytest.mark.parametrize("which,why", [("lineage", "weights changed"), ("ledger", "flag ledger changed")])
def test_a_change_starts_a_run(gate, monkeypatch, which, why):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    _run(gate, "20261222-000000", True)
    doctor._check_serenity_gate()          # first sight: a baseline, no run
    assert not gate.posts
    getattr(gate, which).write_text("changed")
    doctor._check_serenity_gate()
    assert gate.posts and why in gate.posts[0]["reason"]
    doctor._check_serenity_gate()          # covered: not again
    assert len(gate.posts) == 1


def test_the_baseline_survives_a_doctor_restart(gate, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    _run(gate, "20261222-000000", True)
    doctor._check_serenity_gate()
    doctor._serenity_gate.update(weights=None, flags=None, loaded=False)   # a fresh process
    gate.lineage.write_text("new weights")
    doctor._check_serenity_gate()
    assert gate.posts and "weights changed" in gate.posts[0]["reason"]


def test_a_failed_run_alarms_once(gate, monkeypatch):
    monkeypatch.delenv("SERENITY_RUN_ENABLED", raising=False)
    _run(gate, "20261222-000000", False)
    doctor._check_serenity_gate()
    doctor._check_serenity_gate()
    assert [a[0] for a in gate.alarms] == ["serenity"] and "A/probe/voice" in gate.alarms[0][1]


def test_a_failed_run_is_retried_after_a_day(gate, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    _run(gate, "20261221-000000", False, age_h=25)
    doctor._check_serenity_gate()
    assert gate.posts and "retry" in gate.posts[0]["reason"]


def test_the_candidate_doctor_never_starts_runs(gate, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    monkeypatch.setattr(doctor, "DRY_RUN", True)
    doctor._check_serenity_gate()
    assert not gate.posts


def test_maintenance_defers_the_run(gate, monkeypatch):
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: True)
    doctor._check_serenity_gate()
    assert not gate.posts and doctor._serenity_gate["due"]


def test_a_due_run_waits_while_she_sleeps(gate, monkeypatch):
    """b5bh: tier A's probes go through her; a due run waits until she's awake."""
    monkeypatch.setenv("SERENITY_RUN_ENABLED", "1")
    monkeypatch.setattr(doctor, "_core_sleeping", lambda: True)
    doctor._check_serenity_gate()
    assert not gate.posts and doctor._serenity_gate["due"] > time.time() + 600
    monkeypatch.setattr(doctor, "_core_sleeping", lambda: False)
    doctor._serenity_gate["due"] = time.time() - 1
    doctor._check_serenity_gate()
    assert gate.posts and "weekly" in gate.posts[0]["reason"]


def test_core_sleeping_reads_her_state(monkeypatch):
    for state, asleep in (("asleep", True), ("dreaming", True), ("drowsy", True), ("active", False)):
        monkeypatch.setattr(doctor, "urlopen", lambda url, timeout, s=state: _Resp({"state": s}))
        assert doctor._core_sleeping() is asleep
    def down(url, timeout):
        raise OSError("unreachable")
    monkeypatch.setattr(doctor, "urlopen", down)
    assert doctor._core_sleeping() is False
