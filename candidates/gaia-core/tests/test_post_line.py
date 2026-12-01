from gaia_core.utils.prompt_builder import post_line


def test_asks_to_post_get_the_tool_line():
    for ask in ["Post 'Good evening from GAIA' in the general channel on Discord.",
                "Can you send a message to Discord saying hi?", "tell the channel we're starting",
                "Post this in the Grotto", "announce it on discord"]:
        assert "discord" in post_line(ask), ask


def test_other_talk_about_discord_doesnt():
    for ask in ["Tell me about Discord", "What's a channel in Discord?", "say hi to me", "How are you?"]:
        assert post_line(ask) == "", ask
