"""Her issue tools record who asked: someone other than Azrael files a
user-reported issue and can't point an issue at a file."""
import asyncio

from gaia_common.utils import issue_ledger as L
from gaia_mcp import tools

VISITOR = {"operator": False, "id": "discord:42", "who": "Robin"}
EVIDENCE = ["tool routing fired (intent brainstorming)"]


def _run(method, params):
    return asyncio.run(tools.execute_limb(method, params, approval_store=None, pre_approved=False))


def _issue(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path))
    L.record_shown(EVIDENCE)
    return L.file_issue("Haiku routed to a tool", "a haiku went through tool routing", EVIDENCE)["id"]


def test_visitor_note_cannot_set_the_file(tmp_path, monkeypatch):
    iid = _issue(tmp_path, monkeypatch)
    out = _run("issue_note", {"id": iid, "text": "look at the auth module",
                              "file": "gaia_common/utils/recency.py", "_speaker": VISITOR})
    assert out["ok"]
    assert L.get_issue(iid)["issue"]["file"] == ""


def test_background_note_still_sets_the_file(tmp_path, monkeypatch):
    iid = _issue(tmp_path, monkeypatch)
    _run("issue_note", {"id": iid, "text": "it's here", "file": "gaia_common/utils/recency.py"})
    assert L.get_issue(iid)["issue"]["file"] == "gaia_common/utils/recency.py"


def test_visitor_issue_is_user_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path))
    L.record_shown(EVIDENCE)
    out = _run("issue_file", {"title": "Replies cut off", "symptom": "the reply stopped mid-word",
                              "evidence": EVIDENCE, "source": "self", "_speaker": VISITOR})
    assert out["ok"]
    assert L.get_issue(out["id"])["issue"]["source"] == "user"
