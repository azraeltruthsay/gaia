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


def test_no_action_on_a_message_not_addressed_to_her():
    """2026-12-11: 'Save scumming for victory!' (not to her) became file(write)."""
    from gaia_core.cognition.post_guard import refuse_on_ambient
    write = {"action": "write", "path": "/tmp/victory.txt", "content": "Save scumming for victory!"}
    assert refuse_on_ambient("file", write, addressed=False)
    assert refuse_on_ambient("discord", {"action": "post", "content": "x"}, addressed=False)
    assert refuse_on_ambient("file", write, addressed=True) == ""


def test_reads_may_still_run_on_an_ambient_turn():
    from gaia_core.cognition.post_guard import refuse_on_ambient
    from gaia_core.cognition.tool_selector import is_read_only
    reads = [(t, p) for t, p in (("knowledge", {"action": "query", "query": "save scumming"}),
                                 ("web", {"action": "search", "query": "save scumming"}))
             if is_read_only(t, p)]
    assert reads, "expected at least one read-only action in the catalog"
    for tool, params in reads:
        # n89x: only when the message asks for something.
        assert refuse_on_ambient(tool, params, False, "Pat: what's save scumming?") == ""
        assert refuse_on_ambient(tool, params, False, "Pat: save scumming for victory!")
        assert refuse_on_ambient(tool, params, addressed=False)
