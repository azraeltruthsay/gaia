"""12i9: 'look at my post' with nothing of theirs she can see. Names made up."""
import pytest

from gaia_core.cognition.missing_referent import handle, refers_to_own

CH = "discord_channel_100000000000000123"


@pytest.mark.parametrize("text,noun", [
    ("Robin: can you look at my post and flesh it out to an idea that's well formatted?", "post"),
    ("No no, my recent post, not your previous idea.", "post"),
    ("what do you think of what I just sent?", "message"),
    ("can you tidy up my notes?", "notes"),
])
def test_refers_to_own(text, noun):
    assert refers_to_own(text) == noun


@pytest.mark.parametrize("text", [
    "look at my post https://example.com/p/1",
    "what's your favourite post-apocalyptic game?",
    "I love that idea",
    "Robin: " + "a long idea " * 40 + " that's my idea",
])
def test_not_a_pointer(text):
    assert refers_to_own(text) is None


def test_nothing_of_theirs_she_can_see():
    hist = [{"role": "user", "content": "Casey: I like cozy games"},
            {"role": "assistant", "content": "Here's an idea: The Cozy Generator"},
            {"role": "user", "content": "Robin: can you look at my post and flesh it out?"}]
    out = handle("Robin: can you look at my post and flesh it out?", CH, hist, speaker="Robin", records=[])
    assert out.startswith("I don't see a post from you")


def test_their_earlier_message_is_in_history():
    hist = [{"role": "user", "content": "Robin: what about a space probe game?"},
            {"role": "user", "content": "Robin: can you look at my post?"}]
    assert handle("Robin: can you look at my post?", CH, hist, speaker="Robin", records=[]) is None


def test_their_earlier_message_is_in_the_record():
    recs = [{"user": "Robin: what about a space probe game?", "reply": "(I heard this and didn't reply)"}]
    assert handle("can you look at my post?", CH, [], speaker="Robin", records=recs) is None


def test_unknown_speaker_in_a_channel_is_left_to_her():
    assert handle("look at my post", CH, [], speaker="", records=[]) is None


def test_dm_any_earlier_message_counts():
    hist = [{"role": "user", "content": "here's my pitch: pillow forts"}]
    assert handle("thoughts on my pitch?", "discord_dm_42", hist, records=[]) is None
    assert handle("thoughts on my pitch?", "discord_dm_42", [], records=[]).startswith("I don't see a pitch")
