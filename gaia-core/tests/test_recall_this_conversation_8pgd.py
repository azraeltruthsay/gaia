"""8pgd: "Why did you pick that name?" two minutes after she named a cat.
'did you pick' reads as a decision made together, so the turn recalled her
earlier conversations; that search leaves out the turns on screen, found
nothing, and she explained her own name (live, 2026-12-27)."""
import pytest

from gaia_core.cognition import knowledge_router as kr
from gaia_core.cognition import this_conversation as tc
from gaia_core.cognition.nlu.intent_detection import is_conversation_recall

SID = "probe-8pgd-0000abcd"
HISTORY = [
    {"role": "user", "content": "Hi! What's a good name for a lighthouse cat?"},
    {"role": "assistant", "content": "Beacon, Flare, Wick, Lantern, Keeper, Ray, Glimmer."},
]
ASK = "Why did you pick that name?"


@pytest.fixture(autouse=True)
def _palace(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path))
    monkeypatch.setenv(tc.FLAG, "1")


def test_it_is_read_as_a_conversation_recall():
    assert is_conversation_recall(ASK)          # the route this takes


def test_nothing_earlier_means_this_conversation_answers():
    ctx = kr.recall_conversation(SID, ASK, HISTORY)
    texts = [r.content for r in ctx.results]
    assert texts and "Beacon" in texts[0] and texts[0].startswith("Earlier in this conversation")


def test_a_past_question_with_nothing_here_still_finds_nothing():
    ctx = kr.recall_conversation(SID, "Did we decide on a paint colour for the kitchen?", HISTORY)
    assert ctx.results == []                    # "Nothing about ..." stays honest


def test_that_name_points_back_at_the_turn_on_screen():
    assert tc.pointed_nouns(ASK) == ["name"]
    assert tc.refers_back(ASK, SID, HISTORY)


def test_the_route_reads_this_conversation_and_finds_the_names():
    from gaia_core.cognition.turn import retrieval
    k = retrieval.kinds(ASK, HISTORY, None, SID)
    assert k.this_conversation
    ctx = kr.recall_conversation(SID, ASK, HISTORY, topic=k.topic, this_conversation=True)
    assert any("Beacon" in r.content for r in ctx.results)


def test_a_demonstrative_pointing_at_nothing_on_screen_is_not_a_reference():
    assert not tc.points_at_recent("Did you pick that restaurant?", HISTORY)
    assert tc.pointed_nouns("Did we talk about this time last year?") == []
