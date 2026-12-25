"""yj81.1: "What is my archive key?" (told earlier in the chat) sent her selector
to introspect(world). The conversation record held the answer, but the turn
was answered in the tool-answer shape from the world state alone, and she said
she had no archive key, in both gears. A read-only lookup on a turn whose
answer the record found now goes to the full prompt, which carries both."""
from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
from gaia_common.utils.tool_call_parser import TOOL_ANSWER_SYSTEM
from gaia_core.utils import prompt_builder

Q = "What is my archive key?"
RECORD = {"title": "earlier in this conversation", "url": "", "conversation": True,
          "snippet": 'Earlier in this conversation, on Thursday, they said: "My archive key is Tamsin-4471."'}


def _packet(tool="introspect", action="world", record=True):
    fields = [DataField(key="tool_result", value={
        "tool": tool, "params": {"action": action}, "success": True,
        "output": {"ok": True, "text": "Clock: 12:16. Gear 1. Services healthy."}, "error": None})]
    if record:
        fields.append(DataField(key="web_grounding", value={Q: {
            "results": [RECORD], "source": "knowledge_router:conversation", "query": Q,
            "followup": False, "conversation": False}}))
    return CognitionPacket(content=Content(original_prompt=Q, data_fields=fields), intent=Intent(user_intent="chat"))


def test_the_record_holding_it_sends_a_lookup_to_the_full_prompt():
    msgs = prompt_builder.build_from_packet(_packet())
    assert msgs[0]["content"] != TOOL_ANSWER_SYSTEM
    assert "Tamsin-4471" in " ".join(str(m.get("content", "")) for m in msgs)


def test_without_the_record_the_lookup_answers_as_before():
    assert prompt_builder.build_from_packet(_packet(record=False))[0]["content"] == TOOL_ANSWER_SYSTEM


def test_an_action_that_changes_something_keeps_its_answer_shape():
    assert prompt_builder.build_from_packet(_packet("issue", "file"))[0]["content"] == TOOL_ANSWER_SYSTEM


def test_told_here_found_needs_this_conversation():
    assert prompt_builder.told_here_found(_packet())
    assert not prompt_builder.told_here_found(_packet(record=False))


def _failed(record=True):
    p = _packet("worldbuild", "get", record)
    tr = p.content.data_fields[0].value
    tr.update(success=False, output=None, error="invalid literal for int() with base 10: 'brindlewick'")
    return p


def test_a_failed_lookup_doesnt_stand_in_for_the_record_either():
    # w3ee live replay: worldbuild(get) failed and its error became the answer
    msgs = prompt_builder.build_from_packet(_failed())
    assert msgs[0]["content"] != TOOL_ANSWER_SYSTEM
    assert "Tamsin-4471" in " ".join(str(m.get("content", "")) for m in msgs)


def test_without_the_record_a_failed_lookup_is_still_reported():
    assert prompt_builder.build_from_packet(_failed(record=False))[0]["content"] == TOOL_ANSWER_SYSTEM
