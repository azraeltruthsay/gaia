"""a0aw.12: code finds where her evidence came from (a traceback frame or the
log call that writes a quoted line) before she looks; when she names no
place, that function is the place."""
from gaia_common.utils import issue_ledger as L

from gaia_core.cognition import issue_investigation as I
from gaia_core.cognition.issue_investigation import CodeView

AUDIT = '''import logging
logger = logging.getLogger(__name__)


def _ask(prompt):
    try:
        return call(prompt)
    except Exception as e:
        logger.error("Cross-tier audit: Prime call failed: %s", e)
        return None
'''
CLIENT = '''import logging
logger = logging.getLogger(__name__)


def one():
    logger.error(f"call_rpc went wrong: {1}")


def two():
    logger.error(f"call_rpc went wrong: {2}")
'''


def _repo(tmp_path):
    pkg = tmp_path / "candidates" / "gaia-core" / "gaia_core" / "cognition"
    pkg.mkdir(parents=True)
    (pkg / "audit.py").write_text(AUDIT)
    (pkg / "client.py").write_text(CLIENT)
    (tmp_path / "candidates" / "gaia-common" / "gaia_common").mkdir(parents=True)
    return tmp_path


def test_unique_log_writer_is_found(tmp_path):
    ev = ["gaia-core ERROR: Cross-tier audit: Prime call failed: 503"]
    found = CodeView(_repo(tmp_path), evidence=ev).origins()
    assert [(f[0], f[1], f[2], f[4]) for f in found] == [
        ("gaia-core/gaia_core/cognition/audit.py", 9, "_ask", True)]


def test_message_written_twice_is_a_hint_not_a_place(tmp_path):
    ev = ["gaia-core ERROR: [2026-12-08T16:19:49+00:00] call_rpc went wrong: boom"]
    found = CodeView(_repo(tmp_path), evidence=ev).origins()
    assert sorted(f[2] for f in found) == ["one", "two"] and not any(f[4] for f in found)


def test_traceback_frame_beats_the_log_line(tmp_path):
    ev = ['Traceback: File "/app/gaia_core/cognition/audit.py", line 7, in _ask '
          'Cross-tier audit: Prime call failed: x']
    found = CodeView(_repo(tmp_path), evidence=ev).origins()
    assert [(f[1], f[2], f[3]) for f in found] == [(7, "_ask", "the last frame of the traceback")]


def test_prose_finds_nothing(tmp_path):
    assert CodeView(_repo(tmp_path), evidence=["You said: Pascal's wager is an argument"]).origins() == []


def test_investigation_falls_back_to_the_code_found_place(tmp_path):
    repo, base = _repo(tmp_path), tmp_path / "issues"
    base.mkdir()
    ev = ["gaia-core ERROR: Cross-tier audit: Prime call failed: 503"]
    L.record_shown(ev, base=base)
    filed = L.file_issue("Prime call failing", "audit errors", ev, source="initiative", base=base)
    issue = L.get_issue(filed["id"], base=base)["issue"]
    seen = []

    def generate(messages):
        seen.append(messages[-1]["content"])
        return "NOT_FOUND: can't tell"

    out = I.investigate(issue, generate, skills_dir=tmp_path, base=base, repo_root=repo)
    assert "audit.py:9, in _ask()" in seen[0]
    assert out["place"] == "gaia-core/gaia_core/cognition/audit.py::_ask" and out["from_code"]
    assert L.get_issue(filed["id"], base=base)["issue"].get("file") == out["place"]
