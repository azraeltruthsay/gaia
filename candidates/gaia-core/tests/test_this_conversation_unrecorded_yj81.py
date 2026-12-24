"""yj81.1: a session with no record (a drill, a service caller) is read from the
turns still on screen. An empty record isn't "nothing was said": in gear 1 Core
recalled from it and said it didn't know facts that were in its own history."""
import pytest

from gaia_core.cognition import knowledge_router as kr
from gaia_core.cognition import this_conversation as tc

SID = "probe-kvt-0000abcd"   # a drill: never recorded
HISTORY = [
    {"role": "user", "content": "My neighbour's heron is called Okonkwo. Please just acknowledge it."},
    {"role": "assistant", "content": "Noted: Okonkwo is your neighbour's heron."},
    {"role": "user", "content": "The rowing boat I bought is named Velloria."},
    {"role": "assistant", "content": "Acknowledged: Velloria."},
    {"role": "user", "content": "What is my rowing boat named?"},
]


@pytest.fixture(autouse=True)
def _flag(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path))
    monkeypatch.setenv(tc.FLAG, "1")


def test_palace_recall_reads_the_screen_when_there_is_no_record():
    out = tc.palace_result("palace", "recall", {"topic": "neighbour's heron"}, {"ok": True, "lookups": []},
                           SID, "What is my neighbour's heron called?", HISTORY)
    assert out["results"] and "Okonkwo" in out["results"][0]["snippet"]


def test_the_question_on_screen_has_no_reply_and_isnt_an_exchange():
    ex = tc._visible_exchanges(HISTORY)
    assert [e["user"][:10] for e in ex] == ["My neighbo", "The rowing"]


def test_router_recall_reads_the_screen_too():
    ctx = kr.recall_conversation(SID, "What is my rowing boat named?", HISTORY, topic="rowing boat",
                                 this_conversation=True)
    assert ctx.results and "Velloria" in ctx.results[0].content


def test_a_recorded_session_still_reads_its_record_not_the_screen():
    from gaia_common.utils.conversation_memory import ConversationMemory
    sid = "discord_dm_190000000000000044"
    ConversationMemory().record_exchange(sid, "My kite is named Corvanne.", "Corvanne, lovely.")
    out = tc.record_result(sid, "What is my kite named?", history=HISTORY)
    assert "Corvanne" in out["results"][0]["snippet"]
    assert not any("Okonkwo" in r["snippet"] for r in out["results"])


def test_nothing_on_screen_is_still_nothing():
    out = tc.record_result(SID, "What is my kite named?", history=HISTORY)
    assert out["found"] is False
