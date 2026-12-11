"""quz8: a Discord post she wasn't asked for, or into the conversation she's
answering, doesn't go out. Names are made up."""
import pytest

from gaia_core.cognition.post_guard import asks_to_post, refuse_post

GROTTO = "discord_channel_1484003096337191067"


@pytest.mark.parametrize("text", [
    "No no, my recent post, not your previous idea.",      # the 2026-12-11 case
    "can you look at my post and flesh it out?",
    "what did you think of that post?",
    "tell me about your day",
    "Can you tell us what you found?",
    "",
])
def test_not_asks_to_post(text):
    assert not asks_to_post(text)


@pytest.mark.parametrize("text", [
    "Post this in the Grotto: game night is Friday",
    "can you post a reminder there?",
    "please tell Robin the build is green",
    "let everyone know we're starting at 8",
    "share it with the group",
    "send a message to the Grotto",
])
def test_asks_to_post(text):
    assert asks_to_post(text)


def test_never_into_the_conversation_she_is_answering(monkeypatch):
    monkeypatch.delenv("GAIA_DISCORD_CHANNELS", raising=False)
    why = refuse_post("discord", {"action": "post", "content": "hi"}, GROTTO, "post hi in the grotto")
    assert "her reply goes there" in why
    why = refuse_post("discord", {"action": "post", "channel": "grotto"}, GROTTO, "x", forced=True)
    assert why


def test_unasked_post_elsewhere_is_refused(monkeypatch):
    monkeypatch.delenv("GAIA_DISCORD_CHANNELS", raising=False)
    why = refuse_post("discord", {"action": "post", "content": "Robin sent a draft"},
                      "discord_dm_42", "No no, my recent post, not your previous idea.")
    assert why == "nobody asked her to post anything"


def test_asked_post_elsewhere_goes(monkeypatch):
    monkeypatch.delenv("GAIA_DISCORD_CHANNELS", raising=False)
    assert refuse_post("discord", {"action": "post", "content": "Friday!"},
                       "discord_dm_42", "please post in the Grotto that game night is Friday") == ""


def test_other_tools_and_actions_untouched():
    assert refuse_post("web", {"action": "search"}, GROTTO, "my post") == ""
    assert refuse_post("discord", {"action": "read"}, GROTTO, "my post") == ""
