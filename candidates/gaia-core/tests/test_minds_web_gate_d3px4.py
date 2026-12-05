"""d3px.4: the web gate reads both minds' reading where the embedding isn't sure."""

import pytest

from gaia_core.cognition import intent_shadow as s


def minds(a, b, qa=0.97, qb=0.95):
    return {"minds": 2, "readings": [{"mind": "core_gpu", "source": (a, qa)}, {"mind": "prime_cpu", "source": (b, qb)}]}


def test_both_minds_sure_it_is_about_her_skips_the_web():
    assert s.minds_say_no_web(minds("own", "own"), "How many minds or model tiers do you run on?")


@pytest.mark.parametrize("m", [minds("own", "memory"), minds("own", "web"), minds("own", "own", 0.97, 0.7),
                               {"minds": 1, "readings": [{"source": ("own", 0.99)}]}, None])
def test_disagreement_doubt_or_one_mind_leaves_it_to_the_rest(m):
    assert not s.minds_say_no_web(m, "How many minds do you run on?")


@pytest.mark.parametrize("text", ["Try this www.LinkedIn.com/in/someone", "Didn't he get it from the lady in the lake?",
                                  "No, I'm pretty sure it's Sydney.", "Who is the UK prime minister?"])
def test_links_pushback_and_world_questions_keep_the_web(text):
    assert not s.minds_say_no_web(minds("own", "own"), text)


def test_both_minds_reading_a_lookup_rescues_it_from_the_chitchat_skip():
    assert s.minds_say_look_up(minds("web", "memory", 0.9, 0.85))
    assert not s.minds_say_look_up(minds("web", "own"))
    assert not s.minds_say_look_up(minds("web", "web", 0.9, 0.6))
    assert not s.minds_say_look_up(None)


def test_stage0_skips_when_both_minds_read_no_lookup():
    assert s.minds_say_no_lookup(minds("own", "own")) is True
    assert s.minds_say_no_lookup(minds("own", "memory")) is False
    assert s.minds_say_no_lookup(minds("web", "web")) is False
    assert s.minds_say_no_lookup(minds("own", "own", 0.95, 0.7)) is False
    assert s.minds_say_no_lookup({"minds": 1, "readings": [{"source": ("own", 0.99)}]}) is None
    assert s.minds_say_no_lookup(None) is None
