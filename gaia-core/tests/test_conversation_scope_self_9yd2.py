"""9yd2: questions about her own nature aren't questions about the chat.

"Who looks after that thread... if I decided to park you, how would you
feel?" and a pushback after her "the thread is mine to carry" were scoped
to the conversation, so her opinions were judged against the chat record
and replaced by "I can't find that in what we've said here".
"""
import pytest

from gaia_core.cognition import conversation_grounding as CG


@pytest.mark.parametrize("q", [
    "If I decided to park you for a while, how would you feel about that?",
    "What does a shutdown mean for your thread of continuity?",
    "Who looks after the thread: you, or the system around you?",
    "When we decided to retrain you, did it feel like a change?",
])
def test_self_questions_are_not_about_the_chat(q):
    assert not CG._SCOPE_RE.search(q)


@pytest.mark.parametrize("q", [
    "We decided the captain was called Rook.",
    "You told me the harbour was north.",
    "Earlier in this thread I gave you a name.",
    "Scroll up in the thread, it's there.",
    "In our story, who runs the inn?",
])
def test_chat_references_still_scope(q):
    assert CG._SCOPE_RE.search(q)


def test_pushback_after_her_thread_metaphor_is_not_scoped():
    history = [
        {"role": "user", "content": "Who looks after it?"},
        {"role": "assistant", "content": "The system helps, but the thread is mine to carry."},
    ]
    q = ("Hmm, so your Core is akin to your Weights though, isn't it? "
         "A new Core shouldn't change your identity. Same identity, yeah?")
    assert not CG.conversation_scoped(q, "", history)
