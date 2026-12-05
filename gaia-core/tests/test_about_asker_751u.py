"""751u: a question about the asker is answered from who is speaking."""
from gaia_core.cognition.nlu.intent_detection import is_about_asker


def test_questions_about_the_asker():
    for q in ["Who am I?", "Do you know who I am?", "What do you know about me?",
              "Do you remember me?", "What's my name?", "Have we talked before?"]:
        assert is_about_asker(q), q


def test_not_about_the_asker():
    for q in ["Who's Andy?", "What do you know about Mount Rainier?", "Who am I kidding, it's late",
              "Tell me about yourself"]:
        assert not is_about_asker(q), q


def test_a_pronoun_is_not_research():
    from gaia_core.cognition.research_router import detect_research_intent
    assert detect_research_intent("What do you know about me?") is None
    assert detect_research_intent("What do you know about yourself?") is None
    assert detect_research_intent("What do you know about Mount Rainier?") == "Mount Rainier"
