"""w3ee: a plain question takes this chat's record only while its topic is
still live here; drift or a long gap drops it. Everything is made up."""
from datetime import datetime, timedelta, timezone

import pytest

from gaia_core.cognition import this_conversation as tc

SID = "probe-w3ee-00000001"   # a drill: no record, the screen is read
NOW = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
Q = "Who is the chief of Brindlewick?"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path))
    monkeypatch.setattr(tc, "live_topics", lambda sid, h=None, now=None, _f=tc.live_topics: _f(sid, h, now or NOW))


def _chat(start, n_other=0):
    h, t = [], start
    def say(u, r):
        nonlocal t
        h.append({"role": "user", "content": u, "timestamp": t.isoformat()})
        h.append({"role": "assistant", "content": r, "timestamp": t.isoformat()})
        t += timedelta(minutes=1)
    say("Our story is set in a fishing village called Brindlewick.", "Brindlewick it is.")
    say("The chief of Brindlewick is a stern woman named Odrin Vale.", "Odrin Vale, noted.")
    for i in range(n_other):
        say(f"Tell me a soup recipe, number {i}.", f"Here is soup {i}: onions and stock.")
    return h


def test_live_right_after(monkeypatch):
    monkeypatch.setenv("CHAT_TOPIC_WINDOW", "1")
    h = _chat(NOW - timedelta(minutes=5))
    assert "brindlewick" in tc.live_topics(SID, h)
    assert tc.told_plain(Q, SID, h)


def test_dropped_after_the_chat_moves_on(monkeypatch):
    monkeypatch.setenv("CHAT_TOPIC_WINDOW", "1")
    h = _chat(NOW - timedelta(minutes=40), n_other=30)
    assert "brindlewick" not in tc.live_topics(SID, h) and "soup" in tc.live_topics(SID, h)
    assert not tc.told_plain(Q, SID, h)


def test_dropped_after_a_long_gap(monkeypatch):
    monkeypatch.setenv("CHAT_TOPIC_WINDOW", "1")
    h = _chat(NOW - timedelta(hours=10))
    assert not tc.told_plain(Q, SID, h)


def test_off_keeps_the_old_rule(monkeypatch):
    monkeypatch.delenv("CHAT_TOPIC_WINDOW", raising=False)
    assert tc.told_plain(Q, SID, _chat(NOW - timedelta(hours=10), n_other=30))


def test_mentioning_it_again_keeps_it_live(monkeypatch):
    monkeypatch.setenv("CHAT_TOPIC_WINDOW", "1")
    h = _chat(NOW - timedelta(minutes=40), n_other=30)
    h += [{"role": "user", "content": "Back to Brindlewick: the storm hits the harbour.", "timestamp": NOW.isoformat()},
          {"role": "assistant", "content": "Waves break over Brindlewick's wall.", "timestamp": NOW.isoformat()}]
    assert tc.told_plain(Q, SID, h)


@pytest.mark.parametrize("q,latest", [
    ("What were the two questions I asked you a moment ago?", True),
    ("What did I just say?", True),
    ("What was my last message?", True),
    ("what did I ask you first?", True),
    ("What did I say the locker code was?", False),
    ("Can you read back what I told you about the locker?", False),
    ("What did I tell you about Odrin?", False),
])
def test_a_named_topic_is_searched_not_the_latest(q, latest):
    assert tc.asks_for_latest(q) is latest
