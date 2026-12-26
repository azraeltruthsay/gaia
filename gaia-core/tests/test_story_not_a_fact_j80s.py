"""j80s: "Let's make up a story. A lighthouse keeper named Odile finds a brass
key in the fog. Remember that." was kept "as a true fact about this world"
(knowledge add) and filed under technical/infrastructure (palace store); a
later question was answered from it. A story's facts are the story's: the
conversation record keeps them, and finds them (sj4e)."""
from unittest.mock import MagicMock

import pytest

from gaia_core.cognition import post_guard
from gaia_core.cognition.this_conversation import in_a_story

OPEN = "Let's make up a story. A lighthouse keeper named Odile finds a brass key in the fog. Remember that."
STORY = [
    {"role": "user", "content": OPEN},
    {"role": "assistant", "content": "Odile turned the key over in her palm."},
]


@pytest.mark.parametrize("text", [
    OPEN,
    "Let's write a ghost story set in a harbour town.",
    "Once upon a time there was a fox who kept a ledger.",
    "Let's pretend you're a ship's cook.",
    "In our story, the chief is called Odrin.",
])
def test_a_story_starts(text):
    assert in_a_story(text)


@pytest.mark.parametrize("text", [
    "Remember that my dentist appointment is on Tuesday.",
    "Who wrote The Raven?",
    "I read a story about Odile in the paper yesterday.",
])
def test_not_a_story(text):
    assert not in_a_story(text)


def test_a_later_turn_of_the_story_is_still_the_story():
    assert in_a_story("The key opens a locker in the boathouse. Remember that too.", STORY)


def test_out_of_character_ends_it():
    hist = STORY + [{"role": "user", "content": "OK, out of character for a moment."},
                    {"role": "assistant", "content": "Sure."}]
    assert not in_a_story("Remember that my dentist appointment is on Tuesday.", hist)


def test_fact_stores_are_refused_in_a_story_and_lookups_arent():
    said = "The key opens a locker. Remember that."
    assert post_guard.refuse_story_fact("knowledge", {"action": "add", "content": "x"}, said, STORY)
    assert post_guard.refuse_story_fact("palace", {"action": "store", "content": "x"}, said, STORY)
    assert not post_guard.refuse_story_fact("palace", {"action": "recall", "topic": "x"}, said, STORY)
    assert not post_guard.refuse_story_fact("knowledge", {"action": "add", "content": "x"},
                                            "Remember that my locker code is 4412.", [])


def test_the_told_facts_path_doesnt_save_a_line_of_the_story():
    from gaia_core.cognition.agent_core import AgentCore
    core = AgentCore.__new__(AgentCore)
    core.logger = MagicMock()
    core.session_manager = MagicMock(get_history=MagicMock(return_value=STORY))
    core._palace_call = MagicMock(return_value=(True, {"ok": True}))
    assert core._told_fact_reply("Remember this fact: the locker code is 7-3-9-1.", "s-j80s") is None
    core._palace_call.assert_not_called()


def test_outside_a_story_the_same_line_is_saved():
    from gaia_core.cognition.agent_core import AgentCore
    core = AgentCore.__new__(AgentCore)
    core.logger = MagicMock()
    core.session_manager = MagicMock(get_history=MagicMock(return_value=[]))
    core._palace_call = MagicMock(return_value=(True, {"ok": True}))
    core.generate_continuation = MagicMock(side_effect=lambda **kw: iter([{"type": "token", "value": "Noted."}]))
    core._told_fact_reply("Remember this fact: the locker code is 7-3-9-1.", "s-j80s")
    assert core._palace_call.call_args.args[0] == "add_document"


def test_no_web_for_a_story_and_its_followup_reads_the_record():
    from gaia_core.cognition.turn import retrieval
    hist = STORY + [{"role": "user", "content": "The key opens a locker in the boathouse."},
                    {"role": "assistant", "content": "Inside it, a logbook."}]
    q = "What did Odile find in the fog, and what did it open?"
    assert retrieval.web_vetoes(q, hist, "probe-j80s-0000abcd", None, None, None, False)
    plain = [{"role": "user", "content": "Tell me about lighthouses."}, {"role": "assistant", "content": "Sure."}]
    assert not retrieval.web_vetoes("Who built the Eddystone lighthouse?", plain, "probe-j80s-0000abcd",
                                    None, None, None, False)
    import os
    os.environ["THIS_CONVERSATION_RECALL"] = "1"
    try:
        k = retrieval.kinds(q, hist, None, "probe-j80s-0000abcd")
    finally:
        os.environ.pop("THIS_CONVERSATION_RECALL", None)
    assert k.told_here and not k.followup


def test_a_call_and_its_announcement_say_nothing():
    from gaia_core.cognition.voice_gate import only_narration
    assert only_narration("Searching the current story state.")
    assert only_narration("Let me check my memory. ")
    assert not only_narration("Searching the current story state. It was the Starlight's.")
