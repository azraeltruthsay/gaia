"""weco: a short answer came out as "Excalibur. ." The model put a stray "."
on a line of its own; the sentence pass of _suppress_repetition joined the
pieces back with " ", which also flattened every paragraph break."""
from gaia_core.cognition.agent_core import AgentCore


class _Agent:
    _dedup_block = staticmethod(AgentCore._dedup_block)
    _dedup_line_blocks = AgentCore._dedup_line_blocks


def _suppress(text):
    return AgentCore._suppress_repetition(_Agent(), text)


def test_stray_period_on_its_own_line_is_dropped():
    assert _suppress("Excalibur.\n\n.") == "Excalibur."
    assert _suppress("Guinevere.\n.") == "Guinevere."


def test_stray_period_on_the_same_line_is_dropped():
    assert _suppress("Excalibur. .") == "Excalibur."


def test_paragraph_breaks_are_kept():
    text = "The first thing is the lake.\n\nThe second is the stone."
    assert _suppress(text) == text


def test_emoticon_after_a_sentence_stays():
    assert _suppress("Glad we agree on that! :)") == "Glad we agree on that! :)"


def test_lone_punctuation_reply_is_left_alone():
    assert _suppress("?") == "?"


def test_repeated_sentences_still_capped():
    text = "Yes. Yes. Yes. Yes."
    assert _suppress(text) == "Yes. Yes."
