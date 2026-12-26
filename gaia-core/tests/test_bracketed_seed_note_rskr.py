"""rskr: "<THOUGHT_SEED: ghost mechanics, non-corporeal interaction>" opened a
reply (2026-12-25 14:06). The inline pattern took the note and left its "<";
the reply kept in her history began with a bare "<", and her next replies in
that conversation copied it, thought and answer both."""
import pytest

from gaia_core.cognition.deliberation import strip_directives
from gaia_core.cognition.reply_scrub import SeedLineFilter

REPLY = "That's an interesting twist — playing as the ghost could open up unique mechanics."


@pytest.mark.parametrize("note", [
    "<THOUGHT_SEED: ghost mechanics, non-corporeal interaction, environmental manipulation>",
    "[THOUGHT_SEED: ghost mechanics]",
    "(THOUGHT_SEED: ghost mechanics)",
    "<GOAL_SHIFT: talk about the fog>",
    "THOUGHT_SEED: ghost mechanics",
])
def test_a_bracketed_note_goes_with_its_bracket(note):
    assert strip_directives(f"{note}\n{REPLY}") == REPLY


def test_a_bracketed_note_mid_reply_goes_too():
    assert strip_directives(f"{REPLY} <THOUGHT_SEED: fog>") == REPLY


def test_the_stream_filter_drops_a_bracketed_note_line():
    f = SeedLineFilter()
    out = "".join(f.feed(t) for t in ["<THOUGHT", "_SEED: ghost mechanics>\n", REPLY])
    out += f.flush() if hasattr(f, "flush") else ""
    assert out.strip() == REPLY


def test_ordinary_angle_brackets_are_left_alone():
    assert strip_directives("Use <b>bold</b> for 3 < 4.") == "Use <b>bold</b> for 3 < 4."
