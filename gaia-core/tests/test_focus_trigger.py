"""8xr4.23: a heartbeat seed turn mentioning "focus" swapped the whole GPU into
FOCUSING. Only user turns may request it, and only on whole words."""

import pytest

from gaia_core.cognition.agent_core import _wants_focus_transition


@pytest.mark.parametrize("text", [
    "focus on this one please",
    "Can you use prime for this?",
    "think hard about the proof",
    "FOCUSING mode, please",
    # Real requests from her history (2026-11)
    "Can you please Focus and try to use your web tool to recite Jabberwocky for me?",
    "Can you Focus and escalate to Prime for an answer?",
    "Focus on this one: why does ice float on water?",
    "Take your time and think hard: what is 17 times 23?",
    "Think hard: is 391 a prime number?",
    "Focus: what's the integral of x squared?",
    "please focus, this matters",
    "Ok. Focus up and tell me what went wrong",
    "could you really focus on the question",
])
def test_user_focus_request(text):
    assert _wants_focus_transition(text, "discord_dm")
    assert _wants_focus_transition(text, "web")


@pytest.mark.parametrize("source", ["heartbeat", "gaia-doctor", "HEARTBEAT"])
def test_internal_turns_never_shift_gears(source):
    assert not _wants_focus_transition("Refine the focus of the stale documents review", source)
    assert not _wants_focus_transition("focus", source)


@pytest.mark.parametrize("text", [
    "I was so focused today",
    "time to refocus the docs",
    "what's the focal length?",
    "",
    # The word, not a request (2026-11-30: advice cost a 140 s deep-focus turn)
    "That's a good sentiment. Focus on the now rather than the end. Well then, "
    "can you describe your self repair and improvement system?",
    "So with GAIA, we've invented the CFR system. Contextual Focus Resolution",
    "I can't focus today, too tired",
    "my focus is elsewhere this week",
    "we ran a focus group on the new logo",
    "Focus on what you can control.",
])
def test_no_substring_matches(text):
    assert not _wants_focus_transition(text, "discord_dm")
