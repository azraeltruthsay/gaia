"""496d: a tool call written inside her thinking was shown in the channel as
raw markup, though the ambient guard had dropped the call."""
from gaia_core.cognition import inner_voice

CALL = '<tool_call>{"tool":"discord","action":"post","message":"Hi"}</tool_call>'


def test_call_markup_is_left_out_of_the_thinking_shown():
    out = inner_voice.render_thinking(f"Something to say. {CALL}")
    assert "tool_call" not in out and "Something to say." in out


def test_an_unclosed_call_is_left_out_too():
    assert "tool_call" not in inner_voice.render_thinking('Hm. <tool_call>{"tool":"file"')


def test_thinking_that_was_only_a_call_isnt_shown():
    assert not inner_voice.show_thinking("on", CALL)
    assert inner_voice.show_thinking("on", "A real thought.")
