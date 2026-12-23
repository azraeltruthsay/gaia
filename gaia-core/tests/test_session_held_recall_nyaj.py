"""GAIA_Project-nyaj: in gear 1 "What is my locker code?" (told minutes earlier
in the same conversation) was routed by her selector to palace(recall), and
the routed answer carried only the recall's result and the request: she said
the recall didn't have it. A recall for something said in this conversation,
or one that found nothing about the question, is answered from the full
prompt, which carries the conversation. Made-up facts throughout."""
import pytest

from gaia_common.protocols.cognition_packet import (
    CognitionPacket, Content, Context, DataField, Intent, RelevantHistorySnippet,
)
from gaia_common.utils.tool_call_parser import TOOL_ANSWER_SYSTEM
from gaia_core.cognition import session_held as sh
from gaia_core.utils import prompt_builder


@pytest.fixture(autouse=True)
def _flag_on(monkeypatch):
    # The flag ships off (staged enable); these tests exercise it on.
    monkeypatch.setenv("SESSION_HELD_RECALL", "1")

SPORTS = {"ok": True, "found": True, "query": "locker code", "results": [
    {"snippet": "The Harbor Gulls won the regional final 3-1 on Saturday.", "wing": "Library", "score": 0.31}]}


def _packet(question, output, history=(), tool="palace", action="recall"):
    snippets = [RelevantHistorySnippet(id=str(i), role=r, summary=t) for i, (r, t) in enumerate(history)]
    return CognitionPacket(
        content=Content(original_prompt=question, data_fields=[DataField(
            key="tool_result",
            value={"tool": tool, "params": {"action": action, "query": question},
                   "success": True, "output": output, "error": None})]),
        context=Context(relevant_history_snippet=snippets),
        intent=Intent(user_intent="question"),
    )


def _text(messages):
    return " ".join(str(m.get("content", "")) for m in messages)


TOLD = [("user", "My locker code is 7319, remember that for me."),
        ("assistant", "Got it, 7319."),
        ("user", "Anyway, how was your morning?"),
        ("assistant", "Quiet, thanks.")]


def test_said_earlier_is_answered_from_the_conversation():
    messages = prompt_builder.build_from_packet(_packet("What is my locker code?", SPORTS, TOLD))
    assert messages[0]["content"] != TOOL_ANSWER_SYSTEM
    assert "7319" in _text(messages)
    assert "Harbor Gulls" not in _text(messages)


def test_memory_question_without_session_match_still_recalls():
    out = {"ok": True, "found": True, "results": [
        {"snippet": "Azure kite festival moved to the north meadow in May.", "wing": "Episodic"}]}
    history = [("user", "Morning! Busy day ahead."), ("assistant", "Good luck with it.")]
    messages = prompt_builder.build_from_packet(_packet("Where is the kite festival this year?", out, history))
    assert messages[0]["content"] == TOOL_ANSWER_SYSTEM
    assert "north meadow" in _text(messages)


def test_unrelated_recall_falls_back_to_full_prompt():
    messages = prompt_builder.build_from_packet(
        _packet("What is my locker code?", SPORTS, [("user", "Hello there.")]))
    assert messages[0]["content"] != TOOL_ANSWER_SYSTEM
    assert "Harbor Gulls" not in _text(messages)


def test_empty_recall_keeps_tool_answer_shape():
    messages = prompt_builder.build_from_packet(
        _packet("What is my locker code?", {"ok": True, "found": True, "results": []}))
    assert messages[0]["content"] == TOOL_ANSWER_SYSTEM


def test_other_tools_keep_tool_answer_shape():
    # A web search on something said earlier is still answered from the search.
    out = {"results": [{"title": "Tide tables", "snippet": "High tide 6:12 pm."}]}
    messages = prompt_builder.build_from_packet(_packet(
        "When is high tide at Cedar Cove?", out, [("user", "We're going to Cedar Cove at high tide.")],
        tool="web_search", action="search"))
    assert messages[0]["content"] == TOOL_ANSWER_SYSTEM


def test_flag_off_restores_tool_answer_shape(monkeypatch):
    monkeypatch.setenv("SESSION_HELD_RECALL", "0")
    messages = prompt_builder.build_from_packet(_packet("What is my locker code?", SPORTS, TOLD))
    assert messages[0]["content"] == TOOL_ANSWER_SYSTEM


@pytest.mark.parametrize("name,action,want", [
    ("palace", "recall", True), ("palace", "lookups", False), ("palace", "store", False),
    ("palace_search", None, True), ("memory", "recall", True), ("web_search", "search", False),
    ("palace(recall)", None, True),
])
def test_is_recall(name, action, want):
    assert sh.is_recall(name, action) is want


def test_held_in_session_skips_questions_and_the_turn_itself():
    q = "What is my locker code?"
    assert sh.held_in_session(q, [{"role": "user", "summary": q}]) == []
    assert sh.held_in_session(q, [{"role": "user", "summary": "Do you know my locker code?"}]) == []
    assert sh.held_in_session(q, [{"role": "assistant", "summary": "Your locker code is 7319."}]) == []
    assert sh.held_in_session(q, [{"role": "user", "summary": "Locker code: 7319."}]) == ["Locker code: 7319."]


def test_flag_ships_off(monkeypatch):
    monkeypatch.delenv("SESSION_HELD_RECALL", raising=False)
    assert sh.enabled() is False
