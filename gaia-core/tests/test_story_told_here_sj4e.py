"""sj4e: in a story they were making up, she reached for tools and lost the
story (live gear-shift test, 2026-12-25).

- "What did Odile find in the fog, and what did it open?" read as a follow-up
  and was grounded on the web; the record, which held it, was never searched.
- "Inside the locker there's a ship's logbook. Whose ship was it?" shared two
  of five words with the turn that named the locker; the record search wants
  half, and found nothing.
- "The key opens a locker. What might be inside?": her selector judged no tool
  was needed; her reply was nothing but knowledge(search), and she said the
  query didn't go through.
"""
import pytest

from gaia_core.cognition import knowledge_router as kr
from gaia_core.cognition import post_guard
from gaia_core.cognition import this_conversation as tc
from gaia_core.cognition.agent_core import AgentCore
from gaia_core.cognition.turn import retrieval

SID = "probe-sj4e-0000abcd"   # a drill: never recorded, read from the screen
HISTORY = [
    {"role": "user", "content": "Let's make up a story. A lighthouse keeper named Odile finds a brass key in the fog."},
    {"role": "assistant", "content": "Odile turned the key over in her palm; it was cold and worn smooth by salt."},
    {"role": "user", "content": "The key opens a locker in the boathouse. What might be inside?"},
    {"role": "assistant", "content": "A leather pouch with a sea chart, and a compass that never settles."},
]
FOLLOWUP = "What did Odile find in the fog, and what did it open?"
LOGBOOK = "Inside the locker there's a ship's logbook. Whose ship was it?"


@pytest.fixture(autouse=True)
def _flag(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path))
    monkeypatch.setenv(tc.FLAG, "1")


def test_a_followup_on_the_story_also_gets_the_record():
    k = retrieval.kinds(FOLLOWUP, HISTORY, None, SID)
    assert k.told_here         # the record joins it
    # j80s: in a story, the web follow-up is dropped; the record answers alone
    assert not k.followup


def test_a_followup_on_something_told_outside_a_story_keeps_its_grounding_too():
    told = [{"role": "user", "content": "My neighbour Odile found a brass key on the beach this morning."},
            {"role": "assistant", "content": "What a find."}]
    k = retrieval.kinds("What did Odile find on the beach, and what could it open?", told, None, SID)
    assert k.followup and k.told_here


def test_a_told_here_question_the_search_misses_still_finds_the_turn_it_shares_words_with():
    strict = kr.recall_conversation(SID, LOGBOOK, HISTORY, topic=tc.topic(LOGBOOK), this_conversation=True)
    assert not strict.results  # half the words: the bar it missed
    ctx = kr.recall_conversation(SID, LOGBOOK, HISTORY, topic=tc.topic(LOGBOOK), this_conversation=True,
                                 told=True)
    assert ctx.results and "locker" in ctx.results[0].content


def test_told_exchanges_wants_two_shared_words_not_one():
    assert tc.told_exchanges(SID, "Whose fog horn is that?", HISTORY) == []     # "fog" alone
    assert [e["user"][:10] for e in tc.told_exchanges(SID, LOGBOOK, HISTORY)] == ["The key op"]


def test_a_question_not_told_here_gets_no_fallback():
    assert tc.told_exchanges(SID, "Who painted the Mona Lisa?", HISTORY) == []


class _Agent:
    def __init__(self, said):
        self._no_tool_turns = said

    selector_said_no_tool = AgentCore.selector_said_no_tool


def test_selector_said_no_tool_holds_only_for_that_message():
    agent = _Agent({SID: "What might be inside?"})
    assert agent.selector_said_no_tool(SID, "What might be inside?")
    assert not agent.selector_said_no_tool(SID, "Something else")
    assert not agent.selector_said_no_tool("other-session", "What might be inside?")


def test_a_lookup_on_a_no_tool_turn_is_dropped_unless_asked_for():
    agent = _Agent({SID: "What might be inside?", "s2": "Look up who built the Eddystone lighthouse"})
    assert post_guard.unasked_lookup_turn(agent, SID, "What might be inside?")
    assert not post_guard.unasked_lookup_turn(agent, "s2", "Look up who built the Eddystone lighthouse")
    search = {"action": "search", "query": "contacts experts navigation"}
    assert post_guard.refuse_unasked_lookup("knowledge", search, True)
    assert not post_guard.refuse_unasked_lookup("knowledge", search, False)


def test_only_reads_are_dropped_here():
    # a write has its own gates (approval, refuse_on_ambient); this guard leaves it to them
    assert not post_guard.refuse_unasked_lookup("file", {"action": "write", "path": "x.txt"}, True)


def test_a_question_about_the_story_skips_the_told_facts_shortcut():
    """"Remember that." had saved the story's first line; the told-facts path
    answered turn 4 from it alone and said Palace didn't say what the key opened."""
    from unittest.mock import MagicMock
    core = AgentCore.__new__(AgentCore)
    core.logger = MagicMock()
    core.session_manager = MagicMock(get_history=MagicMock(return_value=HISTORY))
    core._palace_call = MagicMock(return_value=(True, {"results": [{"snippet": "Odile found a brass key."}]}))
    assert core._told_fact_reply(FOLLOWUP, SID) is None
    core._palace_call.assert_not_called()
    assert not core._asks_about_this_conversation("Who wrote The Raven?", SID)
