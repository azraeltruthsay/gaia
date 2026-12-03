"""8wom.2: her sleep journal is her reflection, not a record of her past.

Baseline 2026-12-03: asked about her past, she answered with events that never
happened. Her self-journal reached grounding as "my own notes", ranked with
real records and enough to skip any other look for a question about her."""

from gaia_common.utils.lookup_memory import TRUST_WORDS, trust_rank
from gaia_core.cognition import knowledge_router as kr
from gaia_core.cognition.knowledge_router import (
    GroundingContext, GroundingResult, _local_answers, weakest_last)


def _r(tier, source="journal", content="x" * 80):
    return GroundingResult(source=source, trust_tier=tier, content=content)


def test_a_reflection_is_the_weakest_level_and_says_what_it_is():
    assert trust_rank("reflection") < trust_rank("disputed")
    assert "not a record" in TRUST_WORDS["reflection"]


def test_a_reflection_does_not_answer_a_question_about_her():
    assert not _local_answers([_r("reflection")], "What did you do yesterday?")
    # a record of what was said still does
    assert _local_answers([_r("own_record", source="conversation")], "What did we talk about?")


def test_reflections_go_behind_everything():
    refl, told, web = _r("reflection"), _r("told", "palace"), _r("looked_up", "web")
    assert weakest_last([refl, told, web]) == [web, told, refl]


def test_the_best_result_is_never_a_reflection_when_there_is_anything_else():
    ctx = GroundingContext(results=[_r("reflection", content="I built GAVEL."),
                                    _r("told", "palace", "Azrael said X.")])
    assert ctx.best_result.content == "Azrael said X."


def test_journal_search_files_entries_as_reflections(monkeypatch):
    from gaia_core.memory import journal

    class E:
        id, significance, tags, body, context = "2026-12-02-003", 3, ["sleep-cycle"], "My ritual.", "self"
    monkeypatch.setattr(journal, "search_entries", lambda q, k=12: [(E(), 3.0)])
    out = kr._query_journal("what do you do when you wake")
    assert [r.trust_tier for r in out] == ["reflection"]


def test_the_prompt_labels_a_reflection():
    import inspect
    from gaia_core.utils import prompt_builder
    src = inspect.getsource(prompt_builder)
    assert 'r.get("trust") in ("own_record", "reflection")' in src


def test_her_answer_is_not_saved_as_knowledge(monkeypatch):
    """8wom: Q/A pairs of her own answers were filed in the palace with no
    source (one said the Patriots won Super Bowl LVIII)."""
    from gaia_core.utils import mcp_client
    calls = []
    monkeypatch.setattr(mcp_client, "call_jsonrpc", lambda m, p=None, **k: calls.append(m) or {"ok": True})
    kr.save_learned_knowledge("who won super bowl lviii", "The Kansas City Chiefs won it.", "web", True, "general")
    assert "palace_store" not in calls
