"""tif3: the curator's dedup lived only in the running process, and the sleep
cycle re-curates every active session, so each gaia-core restart appended the
same conversations again (four copies of one channel conversation in a day),
and the size cap trimmed older examples to make room. Probe sessions (ids from
the future) were curated as real conversations."""
import pytest

from gaia_core.cognition import conversation_curator as cc

SID = "discord_channel_1234567890123456789"   # 2018: a real-looking snowflake


def _talk(n_pairs=4, extra=""):
    msgs = []
    for i in range(n_pairs):
        msgs.append({"role": "user", "content": f"Question {i} about the harbour tide tables and why they slip{extra}"})
        msgs.append({"role": "assistant", "content": f"Answer {i}: the tables drift because the gauge is read by hand."})
    return msgs


@pytest.fixture
def curator(tmp_path):
    cc.ConversationCurator._curated_keys.clear()
    return cc.ConversationCurator(output_dir=str(tmp_path))


def _restart():
    cc.ConversationCurator._curated_keys.clear()   # what a gaia-core restart does


def test_a_restart_doesnt_append_the_same_conversation_again(curator):
    assert curator.curate(SID, _talk())
    _restart()
    assert not curator.curate(SID, _talk())
    text = open(curator.output_path).read()
    assert text.count("## Discord Channel Conversation") == 1


def test_a_grown_conversation_replaces_its_block(curator):
    curator.curate(SID, _talk(4))
    _restart()
    assert curator.curate(SID, _talk(5))
    text = open(curator.output_path).read()
    assert text.count("## Discord Channel Conversation") == 1 and "Question 4" in text


def test_a_block_written_before_the_marker_is_recognised_by_its_exchanges(curator):
    curator.curate(SID, _talk(4))
    path = curator.output_path
    old = open(path).read()
    open(path, "w").write("\n".join(l for l in old.split("\n") if not l.startswith("<!-- conversation")))
    _restart()
    curator.curate(SID, _talk(5))
    assert open(path).read().count("## Discord Channel Conversation") == 1


def test_different_conversations_both_stay(curator):
    curator.curate(SID, _talk())
    curator.curate("discord_channel_1234567890123456790", _talk(extra=" in winter"))
    assert open(curator.output_path).read().count("## Discord Channel Conversation") == 2


def test_the_marker_doesnt_carry_the_id(curator):
    curator.curate(SID, _talk())
    assert "1234567890123456789" not in open(curator.output_path).read()


def test_probe_sessions_are_not_curated(curator):
    assert cc._test_session("discord_dm_1900000000000000084")       # dated 2029
    assert not cc._test_session(SID)
    assert not cc._test_session("web_0123abcd")
    assert not curator.curate("discord_dm_1900000000000000084", _talk())
