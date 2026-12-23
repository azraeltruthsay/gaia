"""3qhn: every detection in a CodeMind cycle walks DETECT -> ANALYZE -> PROPOSE ->
VALIDATE -> APPLY -> VERIFY on its own. Later detections used to jump
IDLE -> PROPOSE (refused, "Invalid transition") because only the first one
started from DETECT."""
import logging
from types import SimpleNamespace

import pytest

from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler

ORIGINAL = "def f():\n    a = 1\n    return a\n"
FIXED = "def f():\n    a = 2\n    return a\n"
PASS = {"ok": True, "service": "gaia-core", "paths": [], "summary": "2 passed"}
FULL = ["detect", "analyze", "propose", "validate", "apply", "verify", "idle"]


@pytest.fixture
def cycle(tmp_path, monkeypatch):
    root = tmp_path / "candidates" / "gaia-core" / "gaia_core"
    root.mkdir(parents=True)
    targets = []
    for name in ("alpha", "beta", "gamma", "delta"):
        t = root / f"{name}.py"
        t.write_text(ORIGINAL)
        targets.append(t)
    monkeypatch.setenv("CODEMIND_CHANGELOG_PATH", str(tmp_path / "changelog.jsonl"))
    monkeypatch.setenv("CODEMIND_ATTEMPTS_DIR", str(tmp_path / "attempts"))

    from gaia_common.utils import codemind_detector, codemind_engine, codemind_issues, codemind_tests
    queue = [{"issue_type": "import_error", "file_path": str(t), "description": f"{t.stem} is wrong"}
             for t in targets]
    back = []
    monkeypatch.setattr(codemind_issues, "detections", lambda limit=3: [])
    monkeypatch.setattr(codemind_detector, "consume_detections", lambda limit=3: list(queue[:limit]))
    monkeypatch.setattr(codemind_detector, "requeue_detections", lambda ds: back.extend(ds) or len(ds))
    monkeypatch.setattr(codemind_tests, "run_test_step", lambda path, **kw: PASS)
    import gaia_core.cognition.thought_seed as ts
    monkeypatch.setattr(ts, "list_unreviewed_seeds", lambda: [])

    log = []   # (from, to, accepted)
    real = codemind_engine.CodeMindEngine.transition

    def recording(self, new_state):
        before = self.state.value.lower()
        ok = real(self, new_state)
        log.append((before, new_state.value.lower(), ok))
        return ok
    monkeypatch.setattr(codemind_engine.CodeMindEngine, "transition", recording)

    s = SleepTaskScheduler.__new__(SleepTaskScheduler)
    s.config = SimpleNamespace(constants={"CODEMIND": {
        "enabled": True, "dry_run": False, "self_deploy": False, "max_changes_per_cycle": 3,
        "write_regression_test": False, "replay_check": False, "test_retries": 0,
        "validation": {"py_compile": True, "ruff": False, "ast_parse": True, "pytest": True}}})
    s.check_interrupted = lambda: None
    s._codemind_propose_fix = lambda engine, fp, issue, original, cfg, prompt_content=None: FIXED
    return SimpleNamespace(s=s, targets=targets, log=log, back=back, queue=queue)


def _runs(log):
    """The accepted transitions, cut into one run per detection (each starts at DETECT)."""
    runs = []
    for _, to, ok in log:
        if not ok:
            continue
        if to == "detect":
            runs.append([])
        if runs:
            runs[-1].append(to)
    return runs


def test_three_detections_each_go_through_every_stage(cycle, caplog):
    del cycle.queue[3]
    with caplog.at_level(logging.ERROR):
        cycle.s._run_codemind_cycle()
    assert [ok for *_, ok in cycle.log] == [True] * len(cycle.log), cycle.log
    assert "Invalid transition" not in caplog.text
    assert _runs(cycle.log) == [FULL, FULL, FULL]
    for t in cycle.targets[:3]:
        assert t.read_text() == FIXED


def test_a_skipped_detection_does_not_break_the_next(cycle, caplog):
    """The middle one stops at ANALYZE (its file is gone); the third still runs whole."""
    del cycle.queue[3]
    cycle.targets[1].unlink()
    with caplog.at_level(logging.ERROR):
        cycle.s._run_codemind_cycle()
    assert "Invalid transition" not in caplog.text
    assert _runs(cycle.log) == [FULL, ["detect", "analyze", "idle"], FULL]


def test_the_cycle_limit_still_holds(cycle):
    """Three changes trip the breaker: a fourth detection waits for the next cycle."""
    cycle.s.config.constants["CODEMIND"]["max_changes_per_cycle"] = 3
    from gaia_common.utils import codemind_detector
    four = list(cycle.queue)
    codemind_detector.consume_detections = lambda limit=3: four   # the queue gave more than the limit
    cycle.s._run_codemind_cycle()
    assert _runs(cycle.log) == [FULL, FULL, FULL]
    assert cycle.targets[3].read_text() == ORIGINAL
    assert cycle.back and cycle.back[0]["file_path"] == str(cycle.targets[3])
