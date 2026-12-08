"""gjuh.9 / eikr: code finds initiative topics in the system digest; she
judges them; code acts (issue, note, dismiss) and clears what stops."""
import json

import pytest

from gaia_core.cognition import initiative_review as R
from gaia_core.cognition import topic_manager as tm


def _digest(trend="new", still_seen=False, bounce=True):
    shifts = [{"at": "2026-12-08T18:40:35+00:00", "from_state": "awake", "to_state": "parked",
               "trigger": "idle_timeout", "reason": "standby_idle"},
              {"at": "2026-12-08T18:42:06+00:00" if bounce else "2026-12-08T21:42:06+00:00",
               "from_state": "parked", "to_state": "awake", "trigger": "wake_signal", "reason": "gpu_wake"}]
    return {"window_days": 7, "signatures": [
        {"service": "gaia-core", "level": "ERROR", "logger": "GAIA.KnowledgeIngestion", "trend": trend,
         "signature": "write_file failed for <path>: '…' requires human approval",
         "example": "write_file failed for /knowledge/x.md: 'write_file' requires human approval",
         "last24": 3, "total": 90, "first_seen": "2026-12-08T18:56:22+00:00", "last_seen": "2026-12-08T18:56:25+00:00"},
        {"service": "gaia-core", "level": "WARNING", "logger": "GAIA.X", "trend": "steady", "signature": "meh",
         "example": "meh", "last24": 500, "total": 3000, "first_seen": "", "last_seen": ""}],
        "gear_shifts": shifts,
        "issues": [{"id": "gi-1", "title": "jsonrpc 500", "still_seen": still_seen}]}


@pytest.fixture
def topics(tmp_path, monkeypatch):
    p = str(tmp_path / "initiative" / "topics.json")
    monkeypatch.setenv("TOPIC_CACHE_PATH", p)
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path / "issues"))
    return p


def test_topics_from_the_digest(topics):
    found = R.candidates(_digest())
    assert set(found) == {"sig:gaia-core:ERROR:write_file failed for <path>: '…' requires human approval",
                          "gear:wake_after_idle_park", "issue:gi-1"}
    assert "woken 2 min later (reason gpu_wake)" in found["gear:wake_after_idle_park"]["evidence"][0]
    assert not R.candidates(_digest(trend="stopped", still_seen=True, bounce=False))


def test_refresh_adds_then_clears(topics):
    assert R.refresh(_digest(), topics)["added"] == 3
    assert R.refresh(_digest(), topics) == {"added": 0, "cleared": 0, "open": 3}
    r = R.refresh(_digest(trend="stopped", still_seen=True, bounce=False), topics)
    assert r == {"added": 0, "cleared": 3, "open": 0}
    cache = json.loads(open(topics).read())
    assert all(t["resolved_by"] == "code" for t in cache)
    assert R.refresh(_digest(), topics)["added"] == 3  # it came back


def _answer(text):
    seen = []

    def gen(messages):
        seen.append(messages)
        return text
    return gen, seen


def test_she_files_an_issue_with_the_evidence(topics, tmp_path):
    (tmp_path / "d.json").write_text(json.dumps(_digest(bounce=False)))
    gen, seen = _answer("ISSUE: Ingestion can't store told facts\nSYMPTOM: every write needs approval\nCAUSE: unknown")
    out = R.run(gen, digest_path=tmp_path / "d.json", path=topics)
    assert out["reviewed"][0]["outcome"].startswith("issue gi-")
    assert "requires human approval" in seen[0][1]["content"]
    from gaia_common.utils import issue_ledger as L
    issue = next(iter(L.issues().values()))
    assert issue["source"] == "initiative" and any(issue["evidence_verified"])
    top = next(t for t in json.loads(open(topics).read()) if t["key"].startswith("sig:"))
    assert top["resolved"] and top["resolved_by"] == "GAIA"


def test_dismiss_keeps_it_away_and_note_waits_a_day(topics, tmp_path):
    (tmp_path / "d.json").write_text(json.dumps(_digest(still_seen=True, bounce=False)))
    gen, _ = _answer("DISMISS: approval is required by design")
    assert R.run(gen, digest_path=tmp_path / "d.json", path=topics)["reviewed"][0]["outcome"] == "dismissed"
    assert R.refresh(_digest(still_seen=True, bounce=False), topics)["added"] == 0  # still dismissed
    (tmp_path / "d.json").write_text(json.dumps(_digest(still_seen=False, bounce=False)))
    gen, _ = _answer("NOTE: not sure yet")
    assert R.run(gen, digest_path=tmp_path / "d.json", path=topics)["reviewed"][0]["outcome"] == "note"
    gen, seen = _answer("NOTE: again")
    assert R.run(gen, digest_path=tmp_path / "d.json", path=topics)["reviewed"] == []  # waits a day
    assert seen == []


def test_no_digest_no_review(topics, tmp_path):
    assert R.run(lambda m: "x", digest_path=tmp_path / "none.json", path=topics) is None


def test_default_cache_is_off_the_repo(monkeypatch):
    monkeypatch.delenv("TOPIC_CACHE_PATH", raising=False)
    assert tm.topic_cache_path() == "/shared/initiative/topics.json"


def test_symptom_and_cause_without_a_heading_is_a_note():
    d = R.parse("SYMPTOM: The client timed out.\nCAUSE: Likely transient.")
    assert d["kind"] == "note" and d["note"] == "Symptom: The client timed out. Cause: Likely transient."
    assert R.parse("nothing useful") == {}
