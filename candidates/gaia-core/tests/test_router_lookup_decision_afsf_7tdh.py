"""The Knowledge Router's look-up-or-not decision, from both sides.

afsf: a review of her own turns and a request to make something were
looked up (web + journal). 7tdh: a research request and a follow-up about a
dated event were read as chat and nothing was looked up.

Made-up names and paraphrases only; no real messages. The intent label is
what the classifier gave; her readings (minds, goal inference) are absent
here, so this checks the code backstop at the decision point.
"""
from types import SimpleNamespace

import pytest

from gaia_core.cognition.nlu.intent_detection import web_unwarranted
from gaia_core.cognition.turn import retrieval

HISTORY = [
    {"role": "user", "content": "Did you hear Contoso Cloud went down?"},
    {"role": "assistant", "content": "I heard Contoso Cloud had an outage."},
]

# (text, classifier intent, router skips, web allowed, follow-up)
CASES = [
    # afsf: about her own work / something to make: no lookup, no web.
    ("Use your introspect tool to look back over your turns and tell me which one went wrong",
     "other", True, False, False),
    ("Use your introspect tool to look back over your turns and tell me which one went wrong",
     "chat", True, False, False),
    ("Can you review your last reply and tell me if it was fair?", "other", True, False, False),
    ("Write me a haiku about a lighthouse", "brainstorming", True, False, False),
    ("Compose a short poem about the Velmora river", "brainstorming", True, False, False),
    # 7tdh: research requests and dated events: looked up.
    ("Can you do some research on it and track your findings?", "chat", False, True, True),
    ("Not just about Contoso generally, but about the outage that happened last week",
     "chat", False, True, True),
    ("Look into the Fabrikam battery recall from yesterday", "chat", False, True, False),
    ("Please find out why the Larkspur bridge closed", "chat", False, True, False),
    # Ordinary chat stays chat.
    ("hey how are you?", "chat", True, False, False),
    ("Thanks, that helps!", "chat", True, False, False),
    ("I had a long day at work", "chat", True, False, False),
    ("I saw Tomas at the market yesterday", "chat", True, False, False),
    ("That was a fun conversation last week", "chat", True, False, False),
]


@pytest.mark.parametrize("text,intent,skips,web,followup", CASES)
def test_router_decision(text, intent, skips, web, followup):
    skipped, _ = retrieval.skip(text, SimpleNamespace(intent=intent), None, None)
    assert skipped is skips
    assert (web_unwarranted(text) == "") is web
    assert retrieval.kinds(text, HISTORY, False).followup is followup


def test_research_without_an_earlier_exchange_is_not_a_followup():
    assert retrieval.kinds("Can you do some research on it?", [], False).followup is False


def test_review_with_a_source_asked_is_not_skipped_as_self_review():
    from gaia_core.cognition.nlu.intent_detection import is_self_review
    assert is_self_review("Review your answer and check it online") is False
    assert is_self_review("Look over your poem again") is True
