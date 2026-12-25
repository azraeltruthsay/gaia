"""z4k8: a CodeMind fix whose changed lines no earlier test runs is judged
only by her own test, which shows what she believes. It is kept in the
candidate but never self-deploys: it waits for Azrael with the lines named."""
import json
from types import SimpleNamespace

import pytest

from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler

ORIGINAL = "def f():\n    a = 1\n    return a\n"
FIXED = "def f():\n    a = 2\n    return a\n"   # line 2 changed


@pytest.fixture
def run(tmp_path, monkeypatch):
    def go(lines_run):
        root = tmp_path / "candidates" / "gaia-core" / "gaia_core"
        root.mkdir(parents=True, exist_ok=True)
        t = root / "alpha.py"
        t.write_text(ORIGINAL)
        monkeypatch.setenv("CODEMIND_CHANGELOG_PATH", str(tmp_path / "changelog.jsonl"))
        monkeypatch.setenv("CODEMIND_ATTEMPTS_DIR", str(tmp_path / "attempts"))
        monkeypatch.setenv("SHARED_DIR", str(tmp_path / "shared"))
        from gaia_common.utils import (codemind_detector, codemind_issues, codemind_manifest,
                                       codemind_tests)
        seen = {}
        monkeypatch.setattr(codemind_issues, "detections", lambda limit=3: [])
        monkeypatch.setattr(codemind_detector, "consume_detections", lambda limit=3: [
            {"issue_type": "import_error", "file_path": str(t), "description": "alpha is wrong"}][:limit])
        monkeypatch.setattr(codemind_detector, "requeue_detections", lambda ds: len(ds))

        def step(path, **kw):
            seen.update(kw)
            return {"ok": True, "service": "gaia-core", "paths": [], "summary": "2 passed",
                    "lines_run": lines_run}
        monkeypatch.setattr(codemind_tests, "run_test_step", step)
        monkeypatch.setattr(codemind_manifest, "build_manifest_for_files",
                            lambda files, requested_by, evidence: ({"id": "m1", "services": ["gaia-core"],
                                                                    "evidence": evidence}, None))
        monkeypatch.setattr(codemind_manifest, "restart_requests_dir", lambda: str(tmp_path / "self_deploy"))
        import gaia_core.cognition.thought_seed as ts
        monkeypatch.setattr(ts, "list_unreviewed_seeds", lambda: [])
        s = SleepTaskScheduler.__new__(SleepTaskScheduler)
        s.config = SimpleNamespace(constants={"CODEMIND": {
            "enabled": True, "dry_run": False, "self_deploy": True, "max_changes_per_cycle": 3,
            "write_regression_test": False, "replay_check": False, "test_retries": 0,
            "validation": {"py_compile": True, "ruff": False, "ast_parse": True, "pytest": True}}})
        s.check_interrupted = lambda: None
        s._codemind_propose_fix = lambda engine, fp, issue, original, cfg, prompt_content=None: FIXED
        s._run_codemind_cycle()
        review = tmp_path / "shared" / "doctor" / "architect_queue" / "m1.json"
        deploy = tmp_path / "self_deploy" / "m1.json"
        return SimpleNamespace(seen=seen, review=review, deploy=deploy, text=t.read_text())
    return go


def test_a_change_no_earlier_test_runs_waits_for_review(run):
    r = run({1, 3})
    assert r.seen.get("trace") is True
    assert r.text == FIXED and r.review.exists() and not r.deploy.exists()
    m = json.loads(r.review.read_text())
    assert m["status"] == "awaiting_architect" and m["unjudged"] == {"alpha.py": "2"}
    assert any("lines 2" in e for e in m["evidence"])


def test_a_change_the_earlier_tests_run_deploys_as_before(run):
    r = run({1, 2, 3})
    assert r.deploy.exists() and not r.review.exists()


def test_no_trace_reported_counts_as_unjudged(run):
    r = run(None)
    assert r.review.exists()
    assert "no line trace" in json.loads(r.review.read_text())["unjudged"]["alpha.py"]
