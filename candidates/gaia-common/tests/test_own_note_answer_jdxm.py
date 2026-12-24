"""A note she saves on her own isn't the answer (jdxm, 2026-12-24)."""
from gaia_common.utils.tool_call_parser import asked_to_keep, tool_answer_messages


def test_her_own_note_puts_the_question_first():
    msgs = tool_answer_messages("And his castle?", "palace(store)", "Stored: palace_id x, 221 bytes",
                                own_note="King Arthur ruled from Camelot.")
    user = msgs[-1]["content"]
    assert "Camelot" in user and "palace_id" not in user and "Answer what they asked" in user


def test_without_a_note_the_result_is_shown():
    user = tool_answer_messages("And his castle?", "palace(store)", "Stored: palace_id x")[-1]["content"]
    assert "palace_id x" in user


def test_asked_to_keep():
    assert asked_to_keep("Please remember that the code is 7391")
    assert asked_to_keep("Can you save this for later?")
    assert not asked_to_keep("And his castle?")
