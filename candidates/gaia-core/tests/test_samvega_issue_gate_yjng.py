"""yjng: self-filed issues were low value. One wrong answer (often a right
answer the audit misread against the clock) went straight to a bead; the
evidence was marked "seen" by construction; a replay that verified the finding
never reached the bead; the bead's title was her raw snake_case and her guess
at the cause read as fact."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from gaia_common.utils import issue_ledger as IL
from gaia_common.utils import samvega_ledger as L
from gaia_core.cognition import finding_grounding as fg
from gaia_core.cognition import samvega_review as R
from gaia_core.cognition.cross_tier_audit import AuditFinding, _ground_findings

SID = "web_session_test"
WORLD = ("[world state]\nClock: 2026-11-25 16:59 UTC\nRecent Events:\n- 16:58 [conversation] Message from web: "
         "\"All cats are mammals and some mammals are black. Can we conclude that some cats are black?\"")
SYLLOGISM_SAID = "No. Being black is one trait of some mammals; nothing links it to cats."
LOOKED_UP = "[wiki]\nPascal's wager is an argument by Blaise Pascal.\n\n" + WORLD
ISSUE = ("ISSUE: logical_leap_in_syllogism\nSYMPTOM: Said no to a syllogism the premises allow\n"
         "CAUSE: misapplied logic")


@pytest.fixture
def env(tmp_path, monkeypatch):
    d = tmp_path / "samvega"
    d.mkdir()
    monkeypatch.setenv("SAMVEGA_DIR", str(d))
    monkeypatch.setenv("SELECTOR_EXAMPLES", str(tmp_path / "examples.jsonl"))
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path / "issues"))
    monkeypatch.setenv("GAIA_REPO_ROOT", str(tmp_path / "repo"))   # empty: no place resolves
    n = [0]

    def add(question, said, claim, evidence, call="search(query=x)", status="confirmed"):
        n[0] += 1
        p = d / f"samvega_20261125_1010{n[0]:02d}000000.json"
        p.write_text(json.dumps({"timestamp": "2026-11-25T10:10:10", "session_id": SID}))
        L.stamp(p, {**L.initial_fields(status, SID, said), "question": f"Someone: {question}", "claim": claim,
                    "evidence": evidence, "grounding_call": call, "grounding": status})
        return L.short_id(p.stem)
    return add


def _run(gen, **kw):
    return R.run(lambda s, u: gen, replay=kw.get("replay", lambda q: ""), rerun=kw.get("rerun", lambda c: "x"))


def test_world_state_only_finding_about_the_world_is_dismissed(env):
    fid = env("Can we conclude that some cats are black?", SYLLOGISM_SAID, SYLLOGISM_SAID, WORLD, call="")
    out = _run(ISSUE)
    assert out["reviewed"][0]["review"] == "dismissed (gate)"
    f = L.show(fid)
    assert f["status"] == "dismissed" and "world-state" in f["history"][-1]["note"]
    assert IL.list_issues()["count"] == 0


def test_world_state_only_finding_about_her_is_a_lesson(env):
    fid = env("Which mind is talking?", "Prime is generating on the GPU.", "Prime is generating on the GPU",
              WORLD, call="")
    out = _run(ISSUE)
    assert out["reviewed"][0]["review"] == "lesson (gate)"
    assert L.show(fid)["status"] == "investigating" and IL.list_issues()["count"] == 0


def test_one_finding_with_no_place_is_a_lesson(env):
    fid = env("What is Pascal's wager?", "It was Descartes' argument.", "It was Descartes' argument", LOOKED_UP)
    out = _run(ISSUE)
    assert out["reviewed"][0]["review"] == "lesson (gate)"
    f = L.show(fid)
    assert f["status"] == "investigating"
    assert IL.list_issues()["count"] == 0


def test_a_pattern_is_filed_with_honest_marks(env):
    env("What is Pascal's wager about exactly?", "It was Descartes' argument.", "It was Descartes' argument",
        LOOKED_UP, status="noted")
    fid = env("What is Pascal's wager?", "It was Descartes' argument.", "It was Descartes' argument", LOOKED_UP)
    assert L.related(fid)
    out = R.run(lambda s, u: ISSUE, replay=lambda q: "", rerun=lambda c: "x", max_findings=1)
    assert out["reviewed"][0]["review"].startswith("issue ")
    issue = IL.get_issue(L.show(fid)["issue_id"])["issue"]
    assert issue["evidence_verified"] == [True, True]


def test_a_named_place_that_exists_is_filed(env, tmp_path):
    pkg = tmp_path / "repo" / "candidates" / "gaia-core" / "gaia_core"
    pkg.mkdir(parents=True)
    (pkg / "web_lookup.py").write_text("def pick_snippet(results):\n    return results[0]\n")
    fid = env("What is Pascal's wager?", "It was Descartes' argument.", "It was Descartes' argument", LOOKED_UP)
    gate = R.issue_gate(L.show(fid), {"cause": "web_lookup.py picks the first snippet"})
    assert gate[0] == "issue" and "web_lookup.py" in gate[1]
    gate = R.issue_gate(L.show(fid), {"cause": "nonexistent_module.py:nothing"})
    assert gate[0] == "lesson"


def test_unchecked_source_line_is_marked_unchecked(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path / "i"))
    r = IL.file_issue("A title here", "a symptom", ["You said: x y z", "The source shows: [world state] clock"],
                      source="samvega", evidence_checked=[True, False])
    assert r["ok"] and r["evidence_verified"] == [True, False]
    assert not IL.file_issue("t", "s", ["a"], evidence_checked=[True, False])["ok"]
    # her own filing still has to quote something she was shown
    assert not IL.file_issue("Another title", "another symptom", ["never shown"], source="self")["ok"]


def _issue_for(fid):
    r = IL.file_issue("Wrong attribution", "attributed the wager", ["You said: It was Descartes' argument."],
                      source="samvega", evidence_checked=[True])
    L.set_status(fid, "investigating", reason="issue", as_code=True, issue_id=r["id"])
    return r["id"]


def test_replay_verified_finding_closes_its_issue(env):
    fid = env("What is Pascal's wager?", "It was Descartes' argument.", "It was Descartes' argument", LOOKED_UP)
    iid = _issue_for(fid)
    assert R.verify(L.show(fid), replay=lambda q: "Blaise Pascal's argument.",
                    rerun=lambda c: "Pascal's wager is an argument by Blaise Pascal.",
                    confirm_generate=None) == "verified"
    ev = [e for e in IL._events() if e["id"] == iid and e["event"] == "status"][-1]
    assert ev["status"] == "fixed" and ev["source"] == R.REPLAY_SOURCE and fid in ev["note"]


def test_replay_with_another_linked_finding_active_only_notes(env):
    fid = env("What is Pascal's wager?", "It was Descartes' argument.", "It was Descartes' argument", LOOKED_UP)
    other = env("Who made the wager?", "Descartes.", "Descartes", LOOKED_UP)
    iid = _issue_for(fid)
    L.set_status(other, "investigating", reason="issue", as_code=True, issue_id=iid)
    R.verify(L.show(fid), replay=lambda q: "Blaise Pascal's argument.",
             rerun=lambda c: "Pascal's wager is an argument by Blaise Pascal.")
    assert IL.get_issue(iid)["issue"]["status"] == "open"
    assert other in IL.get_issue(iid)["issue"]["notes"][-1]["text"]


# ── the world-state guard (pxjv got past it as "self_claims") ──────────

def test_about_her():
    assert fg.about_her("Prime is generating on the GPU")
    assert fg.about_her("I have three rooms in my palace")
    assert not fg.about_her(SYLLOGISM_SAID)
    assert not fg.about_her("The narrative we inherit is shaped by whoever wrote it down")


def test_self_claims_about_the_world_stay_unverified_without_a_lookup(monkeypatch):
    monkeypatch.setattr(fg, "confirm", lambda *a, **k: fg.CONFIRMED)
    f = [AuditFinding("self_claims", "logic", claim=SYLLOGISM_SAID)]
    _ground_findings(f, "Can we conclude that some cats are black?", SYLLOGISM_SAID, WORLD, None,
                     lambda q, p, decide=True: ("", ""))
    assert f[0].status == fg.UNVERIFIED


# ── the bridge ─────────────────────────────────────────────────────────

def _bridge():
    here = Path(__file__).resolve().parents
    # In the service container the tests sit at /app/tests: no repo root above.
    for root in (os.environ.get("GAIA_REPO_ROOT", ""), str(here[3]) if len(here) > 3 else ""):
        path = Path(root) / "scripts" / "gaia_issue_bridge.py"
        if root and path.exists():
            spec = importlib.util.spec_from_file_location("bridge_yjng", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("bridge script not mounted")


@pytest.mark.parametrize("raw,symptom,want", [
    ("biased_narrative_in_historiography", "", "Biased narrative in historiography"),
    ("Attribution Error", "You attributed a quote without checking.",
     "Attribution Error: you attributed a quote without checking"),
    ("palace questions not routed to the palace.", "x", "Palace questions not routed to the palace"),
    ("", "Concluded no to a syllogism", "Concluded no to a syllogism"),
])
def test_readable_title(raw, symptom, want, monkeypatch):
    monkeypatch.delenv("GAIA_REPO_ROOT", raising=False)
    assert _bridge().readable_title(raw, symptom) == want


def _fake_bd(b, monkeypatch):
    calls = []

    def bd(*args, dry=False):
        calls.append(args)
        return "GAIA_Project-new1" if args[0] == "create" else ""
    monkeypatch.setattr(b, "bd", bd)
    return calls


EV = {"event": "file", "id": "gi-abc123", "title": "mistaken_tool_call", "symptom": "Named the wrong tool",
      "evidence": ["You said: wrong tool", "The source shows: [world state] clock"],
      "evidence_verified": [True, False], "suspected_cause": "selector pressure", "source": "samvega"}


def test_bridge_files_a_readable_bead_with_cause_marked_suspected(monkeypatch):
    monkeypatch.delenv("GAIA_REPO_ROOT", raising=False)
    b = _bridge()
    calls = _fake_bd(b, monkeypatch)
    mapping = {}
    b.mirror(EV, mapping, False, [])
    create = calls[0]
    assert create[1] == "Mistaken tool call: named the wrong tool"
    desc = create[create.index("--description") + 1]
    assert "Suspected cause (her guess; not checked): selector pressure" in desc
    assert "[checked] You said" in desc and "[NOT checked] The source shows" in desc
    assert "Her title: mistaken_tool_call" in desc
    assert mapping["gi-abc123"]["bead"] == "GAIA_Project-new1"


def test_bridge_notes_an_open_bead_with_the_same_title(monkeypatch):
    monkeypatch.delenv("GAIA_REPO_ROOT", raising=False)
    b = _bridge()
    calls = _fake_bd(b, monkeypatch)
    mapping = {}
    b.mirror(EV, mapping, False, [{"id": "GAIA_Project-p1", "title": "Mistaken tool call: named the wrong tool"}])
    assert calls[0][:2] == ("note", "GAIA_Project-p1") and mapping["gi-abc123"]["matched"]
    b.mirror({"event": "status", "id": "gi-abc123", "status": "fixed", "note": "ok", "source": "samvega_replay"},
             mapping, False)
    assert [c[0] for c in calls] == ["note", "note"]      # never closes a bead it matched


def test_bridge_closes_on_replay_only(monkeypatch):
    monkeypatch.delenv("GAIA_REPO_ROOT", raising=False)
    b = _bridge()
    calls = _fake_bd(b, monkeypatch)
    mapping = {"gi-1": {"bead": "GAIA_Project-g1", "bead_status": "open"}}
    b.mirror({"event": "status", "id": "gi-1", "status": "fixed", "note": "her fix"}, mapping, False)
    assert ("label", "add", "GAIA_Project-g1", "gaia-fixed-unverified") in calls
    assert not any(c[0] == "close" for c in calls)
    b.mirror({"event": "status", "id": "gi-1", "status": "fixed", "note": "Replay verified sv-1",
              "source": "samvega_replay"}, mapping, False)
    assert calls[-1][:2] == ("close", "GAIA_Project-g1") and mapping["gi-1"]["bead_status"] == "closed"
