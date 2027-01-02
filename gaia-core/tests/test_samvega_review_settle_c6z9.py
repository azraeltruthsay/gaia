"""c6z9: a finding that can't be replayed settles and stops holding the
review's slots, so the open findings behind it get reviewed."""
import json

import pytest

from gaia_common.utils import issue_ledger as I
from gaia_common.utils import samvega_ledger as L
from gaia_core.cognition import samvega_review as R

SID = "discord_channel_5"


def _finding(d, n, **fields):
    p = d / f"samvega_20261122_10101{n}000000.json"
    p.write_text(json.dumps({"timestamp": f"2026-11-22T10:10:1{n}", "session_id": SID}))
    L.stamp(p, {**L.initial_fields("confirmed", SID, "said"), "claim": "said", "evidence": "source",
                "grounding": "confirmed", "turn_looked_up": False, **fields})
    return L.short_id(p.stem)


@pytest.fixture
def env(tmp_path, monkeypatch):
    d = tmp_path / "samvega"
    d.mkdir()
    monkeypatch.setenv("SAMVEGA_DIR", str(d))
    monkeypatch.setenv("SELECTOR_EXAMPLES", str(tmp_path / "examples.jsonl"))
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path / "issues"))
    return d


def test_stuck_findings_settle_and_the_open_ones_behind_get_reviewed(env):
    lesson = _finding(env, 1, question="Pim: Tell me about the lamp.")
    linked = _finding(env, 2, question="Tova: guard the tiers?")
    opened = [_finding(env, n, question=f"Pim: question {n}?") for n in (3, 4, 5)]
    L.set_status(lesson, "investigating", reason="lesson recorded", as_code=True)
    r = I.file_issue("Tier gap", "symptom", ["You said: the tiers hold"], suspected_cause="unknown", source="samvega", evidence_checked=[True])
    L.set_status(linked, "investigating", reason="issue", as_code=True, issue_id=r["id"])
    seen = []
    gen = lambda s, u: seen.append(u) or "LESSON: look first."
    out = R.run(gen, replay=lambda q: "", rerun=lambda c: "")
    assert L.show(lesson)["status"] == "noted"
    assert L.show(linked)["status"] == "investigating"          # waits on its open issue
    assert [o["id"] for o in out["reviewed"]] == opened and len(seen) == 3
    assert {s["id"]: s["settled"] for s in out["settled"]}[linked].startswith("waits on issue")


def test_a_finding_follows_its_fixed_issue(env):
    linked = _finding(env, 1, question="Tova: guard the tiers?")
    r = I.file_issue("Tier gap", "symptom", ["You said: the tiers hold"], suspected_cause="unknown", source="samvega", evidence_checked=[True])
    L.set_status(linked, "investigating", reason="issue", as_code=True, issue_id=r["id"])
    I.set_status(r["id"], "fixed", note="done", source="test")
    R.run(lambda s, u: "", replay=lambda q: "", rerun=lambda c: "")
    assert L.show(linked)["status"] == "fixed"
