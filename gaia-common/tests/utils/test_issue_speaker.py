"""Who asked is recorded on issues; only she or Azrael can point one at a file,
and an issue a person reported never self-deploys."""

from gaia_common.utils import codemind_issues as C
from gaia_common.utils import issue_ledger as L

VISITOR = {"operator": False, "id": "discord:42", "who": "Robin"}
OPERATOR = {"operator": True, "id": "discord:7", "who": "Op"}
EVIDENCE = ["tool routing fired (intent brainstorming)"]


def _file(base, **kw):
    L.record_shown(EVIDENCE, base=base)
    return L.file_issue("Haiku routed to a tool", "a haiku about a cat went through tool routing",
                        EVIDENCE, base=base, **kw)


def test_visitor_issue_is_recorded_as_user_reported(tmp_path):
    r = _file(tmp_path, source="self", speaker=VISITOR)
    issue = L.get_issue(r["id"], base=tmp_path)["issue"]
    assert issue["source"] == "user"


def test_operator_and_background_keep_their_source(tmp_path):
    r = _file(tmp_path, source="self", speaker=OPERATOR)
    assert L.get_issue(r["id"], base=tmp_path)["issue"]["source"] == "self"


def test_visitor_note_keeps_text_but_not_file(tmp_path):
    iid = _file(tmp_path)["id"]
    assert L.note_issue(iid, "look here", base=tmp_path, file="gaia_common/utils/recency.py",
                        speaker=VISITOR)["ok"]
    issue = L.get_issue(iid, base=tmp_path)["issue"]
    assert issue["file"] == "" and issue["notes"][-1]["text"] == "look here"


def test_visitor_status_cannot_set_file(tmp_path):
    iid = _file(tmp_path)["id"]
    L.set_status(iid, "investigating", base=tmp_path, file="gaia_common/utils/recency.py", speaker=VISITOR)
    assert L.get_issue(iid, base=tmp_path)["issue"]["file"] == ""


def test_operator_and_her_own_notes_can_set_file(tmp_path):
    iid = _file(tmp_path)["id"]
    L.note_issue(iid, "here", base=tmp_path, file="a.py", speaker=OPERATOR)
    assert L.get_issue(iid, base=tmp_path)["issue"]["file"] == "a.py"
    L.note_issue(iid, "no, here", base=tmp_path, file="b.py")
    assert L.get_issue(iid, base=tmp_path)["issue"]["file"] == "b.py"


def test_detection_marks_user_reported_issues(tmp_path):
    repo = tmp_path / "repo"
    pkg = repo / "candidates" / "gaia-core" / "gaia_core"
    pkg.mkdir(parents=True)
    (pkg / "routing_rules.py").write_text("def f():\n    return 1\n")
    base = tmp_path / "issues"
    mine = _file(base, source="self")["id"]
    L.note_issue(mine, "it's f()", base=base, file="gaia_core/routing_rules.py")
    [d] = C.detections(base=base, repo_root=repo)
    assert d["metadata"]["reported_by_user"] is False

    base2 = tmp_path / "issues2"
    theirs = _file(base2, source="user")["id"]
    L.note_issue(theirs, "it's f()", base=base2, file="gaia_core/routing_rules.py")
    [d2] = C.detections(base=base2, repo_root=repo)
    assert d2["metadata"]["reported_by_user"] is True
