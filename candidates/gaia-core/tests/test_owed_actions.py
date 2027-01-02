"""What she said she'd do and didn't (owed_actions, 2027-01-02)."""
import pytest

from gaia_core.cognition import owed_actions as oa
from gaia_core.memory.session_manager import Session


class _SM:
    def __init__(self):
        self.sessions = {}
        self.saved = 0

    def get_or_create_session(self, sid):
        return self.sessions.setdefault(sid, Session(sid, "default"))

    def _save_state(self):
        self.saved += 1


@pytest.fixture(autouse=True)
def _log(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))


REQ = "Could you draw a friendly lighthouse with this palette?"


def test_she_is_asked_and_a_yes_is_a_pick():
    sm, seen = _SM(), []
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1000)
    gen = lambda m: seen.append(m) or "THOUGHT: I promised it\nDO IT: YES"
    assert oa.pick(sm, "s", gen, now=1500) == {"text": REQ, "speaker": "Pim", "owed": True}
    assert "Pim asked me" in seen[0][1]["content"] and "sketch(draw)" in seen[0][1]["content"]
    assert sm.sessions["s"].meta["owed"] == []          # asked once


def test_she_can_let_it_go():
    sm = _SM()
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1000)
    assert oa.pick(sm, "s", lambda m: "THOUGHT: moved on\nDO IT: NOTHING", now=1500) is None
    assert sm.sessions["s"].meta["owed"] == []


def test_no_mind_to_ask_keeps_it_for_next_time():
    sm = _SM()
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1000)
    assert oa.pick(sm, "s", lambda m: "", now=1500) is None
    assert [o["request"] for o in sm.sessions["s"].meta["owed"]] == [REQ]
    assert sm.sessions["s"].meta["owed"][0]["at"] == 1000


def test_stale_and_capped():
    sm = _SM()
    for i in range(5):
        oa.record(sm, "s", "Pim", f"{REQ} {i}", "sketch", "draw", now=1000 + i)
    assert len(sm.sessions["s"].meta["owed"]) == oa.MAX
    assert oa.take(sm, "s", now=1000 + oa.MAX_AGE_S + 10) is None
    assert sm.sessions["s"].meta["owed"] == []


def test_same_request_once_and_nothing_for_an_unknown_session():
    sm = _SM()
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1)
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=2)
    assert len(sm.sessions["s"].meta["owed"]) == 1
    assert oa.pick(sm, "other", lambda m: "DO IT: YES") is None


def test_after_a_yes_the_same_message_is_due_once():
    sm = _SM()
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1000)
    assert oa.pick(sm, "s", lambda m: "DO IT: YES", now=1500)
    assert oa.due("s", "Tell me a joke", now=1510) is None          # another message
    o = oa.due("s", REQ + "\n\n[the file she reads]", now=1520)
    assert o["tool"] == "sketch" and o["asker"] == "Pim"
    assert oa.due("s", REQ, now=1530) is None                       # taken


def test_a_yes_is_due_only_for_a_while():
    sm = _SM()
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1000)
    assert oa.pick(sm, "s", lambda m: "DO IT: YES", now=1500)
    assert oa.due("s", REQ, now=1500 + oa.DUE_S + 1) is None


def test_no_yes_nothing_due():
    sm = _SM()
    oa.record(sm, "s", "Pim", REQ, "sketch", "draw", now=1000)
    oa.pick(sm, "s", lambda m: "DO IT: NOTHING", now=1500)
    assert oa.due("s", REQ, now=1510) is None
