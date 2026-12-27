"""jqjb / 4xw7: a question about something said earlier in this conversation
searches this session's own record (THIS_CONVERSATION_RECALL). All names,
codes and ids here are made up."""
from types import SimpleNamespace

import pytest

from gaia_common.utils.conversation_memory import ConversationMemory
from gaia_core.cognition import this_conversation as tc

SID = "discord_dm_190000000000000042"
OTHER = "discord_dm_190000000000000043"
STORY = [
    ("Let's make up a story set in a fishing village called Quellmarsh.", "Quellmarsh it is."),
    ("The village chief is named Tamsin Orrow.", "Tamsin Orrow, the chief."),
    ("The harbour locker code is 4-8-2-6.", "Locker code 4-8-2-6, noted."),
]


@pytest.fixture
def palace(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path))
    monkeypatch.setenv(tc.FLAG, "1")
    mem = ConversationMemory()
    for i, (said, reply) in enumerate(STORY):
        mem.record_exchange(SID, said, reply, ts=f"2026-01-01T10:0{i}:00+00:00")
    return mem


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv(tc.FLAG, raising=False)
    assert not tc.enabled()


def test_topic_drops_the_pointing_back():
    assert tc.topic("What was the locker code in our story again?") == "locker code"
    assert tc.topic("Can you read back what I told you about the chief?") == "chief"


@pytest.mark.parametrize("q", [
    "What was the locker code again?",
    "Remind me what the locker code was.",
    "In our story, who was the chief?",
    "Do you remember who the village chief was?",
])
def test_refers_back_when_told_here(palace, q):
    assert tc.refers_back(q, SID, [])


def test_a_plain_question_on_a_made_up_name_gets_the_record(palace):
    # no pointing back: the record joins its usual grounding instead
    assert not tc.refers_back("Who is the chief of Quellmarsh?", SID, [])
    assert tc.told_plain("Who is the chief of Quellmarsh?", SID, [])


def test_strong_reference_needs_no_record(palace):
    assert tc.refers_back("What happened in our story so far?", OTHER, [])
    assert tc.refers_back("Can you read back what I told you?", OTHER, [])


@pytest.mark.parametrize("q", [
    "What was the locker code again?",           # not said in this session
    "What is the capital of Portugal?",
    "Look up the locker code standard https://example.com/x",
    "The chief is tired.",                        # not asked
])
def test_not_a_reference(palace, q):
    assert not tc.refers_back(q, OTHER, [])


def test_question_alone_holds_nothing(palace, tmp_path):
    mem = ConversationMemory()
    mem.record_exchange(OTHER, "What was the locker code?", "I don't know.", ts="2026-01-01T11:00:00+00:00")
    assert not tc.told_here(OTHER, "What was the locker code again?", [])


def test_kinds_routes_to_this_conversation(palace):
    from gaia_core.cognition.turn import retrieval
    k = retrieval.kinds("What was the locker code again?", [], None, SID)
    assert k.conv_recall and k.this_conversation and k.topic == "locker code"


def test_kinds_flag_off_leaves_it(palace, monkeypatch):
    from gaia_core.cognition.turn import retrieval
    monkeypatch.setenv(tc.FLAG, "0")
    k = retrieval.kinds("What was the locker code again?", [], None, SID)
    assert not k.conv_recall and not k.this_conversation


def test_where_were_we_stays_on_screen(palace):
    from gaia_core.cognition.turn import retrieval
    k = retrieval.kinds("Where were we?", [], None, SID)
    assert k.recent_recall and not k.this_conversation


def test_recall_this_conversation_includes_visible_turns(palace):
    from gaia_core.cognition.knowledge_router import recall_conversation
    history = [{"role": "user", "content": STORY[2][0]}, {"role": "assistant", "content": STORY[2][1]}]
    ctx = recall_conversation(SID, "What was the locker code again?", history,
                              topic="locker code", this_conversation=True)
    assert any("4-8-2-6" in r.content for r in ctx.results)
    # Without the mode, the exchange on screen comes in only when nothing earlier
    # does (8pgd): a recall is answered from the record in place of the prompt,
    # so leaving it out left her with neither.
    old = recall_conversation(SID, "What did I say the locker code was?", history)
    assert [r.title for r in old.results] == ["earlier in this conversation"]


def test_tool_routing_skips_selector(palace):
    from gaia_core.cognition.turn import tool_routing
    routed = tool_routing.Routed(packet=None)
    assert tool_routing.skip_reason(routed, "What was the locker code again?", False, lambda _q: False, SID, [])
    assert not tool_routing.skip_reason(routed, "What was the locker code again?", False, lambda _q: False,
                                        OTHER, [])


def test_working_set_read_redirected(palace):
    out = tc.redirect("file", "read", {"path": "/shared/gaia_state/cfr/conv_x.json"}, SID,
                      "Can you read back the locker code?")
    assert out and any("4-8-2-6" in r["snippet"] for r in out["results"])
    assert tc.redirect("file", "read", {"path": "/knowledge/notes.md"}, SID, "read it") is None
    assert tc.redirect("read_file", None, {"path": "/shared/gaia_state/cfr/a.json"}, SID, "x") is not None


def test_working_set_redirect_off(palace, monkeypatch):
    monkeypatch.setenv(tc.FLAG, "0")
    assert tc.redirect("file", "read", {"path": "/shared/gaia_state/cfr/a.json"}, SID, "x") is None


def test_palace_recall_about_story_drops_lookups(palace):
    output = {"ok": True, "lookups": [{"fact": "The team gathered in the locker room.", "source": "a sports page"}],
              "results": []}
    out = tc.palace_result("palace", "recall", {"topic": "locker code"}, output, SID,
                           "What was the locker code again?", [])
    assert out["lookups"] == [] and any("4-8-2-6" in r["snippet"] for r in out["results"])


def test_palace_recall_elsewhere_untouched(palace):
    output = {"ok": True, "lookups": [{"fact": "Tungsten melts at 3422 C."}], "results": []}
    out = tc.palace_result("palace", "recall", {"topic": "tungsten"}, output, SID,
                           "What is the melting point of tungsten?", [])
    assert out is output


def test_unrelated_note(palace):
    assert tc.unrelated_note("What was the locker code?", "- The team gathered in the locker room.")
    assert tc.unrelated_note("What was the locker code?", "- the locker code is 4-8-2-6") == ""
    assert tc.unrelated_note("What was the locker code?", "(no results)") == ""


def test_prompt_builder_marks_unrelated_recall(palace):
    from gaia_core.utils.prompt_builder import _unrelated_recall_text
    packet = SimpleNamespace(content=SimpleNamespace(original_prompt="What was the locker code?"))
    text = _unrelated_recall_text(packet, "palace", "recall", "- The team met in the locker room.")
    assert text.startswith("Nothing it returned is about what they asked")
    assert _unrelated_recall_text(packet, "web", "search", "- locker room") == "- locker room"


def test_keep_after_archive(monkeypatch):
    from gaia_core.memory.session_manager import _keep_after_archive
    monkeypatch.delenv("SESSION_KEEP_AFTER_ARCHIVE", raising=False)
    assert _keep_after_archive(20) == 8
    monkeypatch.setenv("SESSION_KEEP_AFTER_ARCHIVE", "12")
    assert _keep_after_archive(20) == 12
    monkeypatch.setenv("SESSION_KEEP_AFTER_ARCHIVE", "40")
    assert _keep_after_archive(20) == 18


# ── a plain question keeps its usual path; pointing back takes the record ──
_STORY = [{"role": "user", "content": "Let's write a story. The engineer Talia Venn works at a lighthouse "
                                      "on Graymoor Point, and her keycard PIN is 4417."},
          {"role": "assistant", "content": "Talia Venn climbs the lighthouse stairs."},
          {"role": "user", "content": "I'm going to Paris next week, the Eiffel Tower is on my list."},
          {"role": "assistant", "content": "Lovely!"}]


def test_a_world_question_that_shares_words_is_not_pointing_back(monkeypatch):
    monkeypatch.setenv("THIS_CONVERSATION_RECALL", "1")
    from gaia_core.cognition import this_conversation as tc
    monkeypatch.setattr(tc, "_record", lambda sid: [])
    q = "Where is the Eiffel Tower?"
    assert not tc.refers_back(q, "fake_session_1", _STORY)
    assert tc.told_plain(q, "fake_session_1", _STORY)       # the record joins, the world still answers


def test_a_plain_question_on_a_made_up_detail_gets_the_record(monkeypatch):
    monkeypatch.setenv("THIS_CONVERSATION_RECALL", "1")
    from gaia_core.cognition import this_conversation as tc
    monkeypatch.setattr(tc, "_record", lambda sid: [])
    assert tc.told_plain("Where does Talia work?", "fake_session_1", _STORY)   # works ~ work


def test_pointing_back_needs_something_told_here(monkeypatch):
    monkeypatch.setenv("THIS_CONVERSATION_RECALL", "1")
    from gaia_core.cognition import this_conversation as tc
    monkeypatch.setattr(tc, "_record", lambda sid: [])
    assert tc.refers_back("What was Talia's PIN again?", "fake_session_1", _STORY)
    assert not tc.refers_back("What was the boiling point of tin again?", "fake_session_1", _STORY)
    for q in ("Who wrote Moby Dick?", "What is 7 times 6?", "What's the weather in Seattle today?"):
        assert not tc.refers_back(q, "fake_session_1", _STORY) and not tc.told_plain(q, "fake_session_1", _STORY)


def test_record_joins_the_usual_grounding():
    from gaia_core.cognition.knowledge_router import GroundingContext
    from gaia_core.cognition.turn import retrieval
    base = GroundingContext(results=["world"], sources_queried=["web"])

    class _Rec:
        results = ["record"]

    import gaia_core.cognition.knowledge_router as kr
    orig = kr.recall_conversation
    kr.recall_conversation = lambda *a, **k: _Rec()
    try:
        out = retrieval._with_record(base, "fake_session_1", "Where does Talia work?", [], "Talia work")
    finally:
        kr.recall_conversation = orig
    assert out.results == ["record", "world"] and out.sources_queried[0] == "conversation"


import pytest as _pytest


@_pytest.mark.parametrize("text", ["What were the two questions I asked you just a moment ago?",
                                   "What did I ask you a minute ago?", "Did I ask you about the ship?"])
def test_asking_what_was_asked_points_back(text):
    from gaia_core.cognition.this_conversation import weak_reference
    assert weak_reference(text)


@_pytest.mark.parametrize("text,n", [("What were the two questions I asked you just a moment ago?", 2),
                                     ("What did I just say?", 3), ("Read back my last three messages", 3)])
def test_what_they_asked_reads_the_latest_exchanges(text, n, monkeypatch):
    from gaia_core.cognition import this_conversation as tc
    assert tc.asks_what_was_said(text) and tc.refers_back(text, "s-none")
    assert tc._how_many(text) == n


def test_a_question_about_a_topic_is_not_what_was_said():
    from gaia_core.cognition import this_conversation as tc
    assert not tc.asks_what_was_said("What year did the Berlin Wall fall?")
    assert not tc.asks_what_was_said("What do you think I should cook tonight?")
