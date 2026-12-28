"""93av: "go on" was answered from a remembered lookup (an unrelated poem,
question match 1.00 by word overlap) instead of continuing the task."""
import pytest

import gaia_core.cognition.knowledge_router as K
from gaia_core.memory.conversation_cfr import is_continuation


@pytest.mark.parametrize("msg", ["go on", "Go on.", "ok, continue", "keep going", "carry on please", "proceed"])
def test_a_continuation_never_reaches_lookup_memory(msg, monkeypatch):
    called = []
    monkeypatch.setattr(K, "_query_lookup_memory", lambda q: called.append(q) or [])
    assert K.recall_answer(msg) is None
    assert called == []
    assert is_continuation(msg)


@pytest.mark.parametrize("msg", ["go on, who wrote Do Not Go Gentle?", "What is the boiling point of water?",
                                 "Can you continue the story about the lighthouse keeper?"])
def test_a_question_still_can(msg, monkeypatch):
    called = []
    monkeypatch.setattr(K, "_query_lookup_memory", lambda q: called.append(q) or [])
    K.recall_answer(msg)
    assert called == [msg]
    assert not is_continuation(msg)
