"""8ebr.5: notes to herself never reach the person, inline or not."""
from gaia_core.cognition.deliberation import strip_directives


def test_inline_seed_is_dropped():
    t = "My immune system flagged a concern. Let me check. (THOUGHT_SEED: immune_system_concern)"
    assert strip_directives(t) == "My immune system flagged a concern. Let me check."


def test_trailing_and_line_directives_are_dropped():
    assert strip_directives("Sure thing. GOAL_SHIFT: talk about trains") == "Sure thing."
    assert strip_directives("Hello.\nTHOUGHT_SEED: look into X\nBye.") == "Hello.\nBye."


def test_ordinary_text_is_untouched():
    t = "A thought seed is a note she keeps (seeds: grow later)."
    assert strip_directives(t) == t
