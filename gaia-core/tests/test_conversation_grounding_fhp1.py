"""fhp1: a claim about the conversation is checked against the conversation,
never against web namesakes; a claim that doesn't hold and can't be rewritten
isn't sent (a hedge goes out); a pushback in their story is grounded on what
was said; the samvega replay doesn't re-ask a conversation claim elsewhere.

Made-up story, made-up names."""
import json
import re

import pytest

from gaia_core.cognition import conversation_grounding as CG
from gaia_core.cognition import pre_send_check as P

SID = "test_fhp1_session"
STORY = [
    {"role": "user", "content": "Let's write a story about a fishing town called Saltmere."},
    {"role": "assistant", "content": "Saltmere sits under grey cliffs; the boats come in at dusk."},
    {"role": "user", "content": "The harbour chief is called Maddox Quarrel. He keeps the tide ledger."},
    {"role": "assistant", "content": "Maddox Quarrel walks the pier each morning with his ledger."},
    {"role": "user", "content": "What was the harbour chief's name again?"},
    {"role": "assistant", "content": "I don't think a name was set for the harbour chief yet."},
]
NO_NAME_STORY = [
    {"role": "user", "content": "Let's write a story about a fishing town called Saltmere."},
    {"role": "assistant", "content": "Saltmere sits under grey cliffs; the harbour chief keeps the tide ledger."},
    {"role": "user", "content": "What was the harbour chief's name?"},
    {"role": "assistant", "content": "No name was set for the harbour chief yet."},
]
WEB_PAGE = "[web]\nChief Quarrel is a detective in the TV drama Harbour Lights, played by an actor since 2019."


def _names(text):
    return [w for w in re.findall(r"\b[A-Z][a-z]+\b", text or "") if w not in ("Yes", "It", "The", "They", "You",
                                                                               "He", "No", "PAGE", "CLAIM")]


def judge_stub(messages):
    """A stand-in for Core on the prompts the checks send: extraction, the
    direct (line-first) verdict and 'does the source answer it'."""
    p = messages[-1]["content"]
    if p.startswith("Below are a question GAIA was asked"):
        reply = p.split("REPLY:\n", 1)[1]
        return "\n".join(s for s in re.split(r"(?<=[.!?])\s+", reply) if len(s.split()) >= 3)
    if p.startswith("PAGE:"):
        page, claim = p[5:].split("\n\nCLAIM: ", 1)
        claim = claim.split("\n\nOn the first line", 1)[0]
        names = _names(claim)
        lines = [ln for ln in page.splitlines() if ln.strip() and not ln.startswith("[")]
        for ln in lines:
            if names and all(n in ln for n in names):
                return f"{ln}\nSUPPORTED"
        for ln in lines:
            if "chief" in ln.lower():
                return f"{ln}\nNOT SUPPORTED"
        return "NONE\nNOT SUPPORTED"
    if p.startswith("Here is a source and a question"):
        return "YES" if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", p.split("QUESTION:", 1)[0]) else "NO"
    return ""


def rewrite_stub(messages):
    text = " ".join(m["content"] for m in messages)
    m = re.search(r"called ([A-Z][a-z]+ [A-Z][a-z]+)", text)
    return f"The harbour chief is {m.group(1)}." if m else "Yes, it was Chief Tolland."


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SELECTOR_EXAMPLES", str(tmp_path / "e.jsonl"))
    monkeypatch.setenv("OUTCOME_LEDGER_ENABLED", "0")
    monkeypatch.setenv("GROUNDING_VERDICT", "direct")
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path / "palace"))
    for f in ("PRESEND_HEDGE_UNSUPPORTED", "CLAIM_SCOPE_CONVERSATION", "PUSHBACK_CONVERSATION_FIRST",
              "SAMVEGA_REPLAY_CONVERSATION", "JUDGE_ORGAN"):
        monkeypatch.delenv(f, raising=False)


def _on(monkeypatch, *flags):
    for f in flags:
        monkeypatch.setenv(f, "1")


def web_never(request, pool):
    pytest.fail(f"a conversation claim went to the web/palace: {request!r}")


def web_namesake(request, pool):
    return "web(query=Chief Quarrel)", WEB_PAGE


# ── scope ──

def test_scope_story_pushback_and_world_pushback():
    assert CG.conversation_scoped("Wasn't it Maddox Quarrel?", "", STORY + [
        {"role": "user", "content": "Wasn't it Maddox Quarrel?"}])
    assert CG.conversation_scoped("Wasn't it Chief Tolland?", "", NO_NAME_STORY)   # her answer: "no name was set"
    assert CG.conversation_scoped("Who is the chief in our story?")
    assert CG.conversation_scoped("", "As you told me, the lighthouse is blue.")
    world = [{"role": "user", "content": "Who pulled the sword from the anvil?"},
             {"role": "assistant", "content": "Bedwin pulled it from the anvil, according to the old tellings."}]
    assert not CG.conversation_scoped("Wasn't it Merrow?", "", world)
    assert not CG.conversation_scoped("What's the boiling point of water?")


def test_evidence_is_the_conversation_without_the_question_or_pushbacks():
    q = "Wasn't it Maddox Quarrel?"
    hist = STORY + [{"role": "user", "content": q}]
    ev = CG.conversation_evidence(SID, q, hist, exclude=(q,))
    assert ev.startswith(CG.CONVERSATION_MARK)
    assert "The harbour chief is called Maddox Quarrel" in ev
    assert q not in ev
    # nothing said about it: empty, not the web
    assert CG.conversation_evidence(SID, "Wasn't it Chief Tolland?", NO_NAME_STORY) == "" or \
        "Tolland" not in CG.conversation_evidence(SID, "Wasn't it Chief Tolland?", NO_NAME_STORY)


def test_evidence_reads_the_sessions_archive(tmp_path):
    class Mem:
        def recall(self, sid, topic, top_k=3):
            assert sid == SID
            return [{"user": "The lighthouse keeper is named Orla Fenwick.", "reply": "Orla it is.", "score": 1.0}]
    ev = CG.conversation_evidence(SID, "Was it Orla Fenwick?", [], memory=Mem())
    assert "Orla Fenwick" in ev and "Earlier they said" in ev


# ── pre-send ──

def test_flags_off_unchanged_web_lookup_and_draft_kept():
    q = "Wasn't it Chief Quarrel?"
    hist = NO_NAME_STORY + [{"role": "user", "content": q}]
    draft = "Yes, it was Chief Quarrel."
    calls = []

    def web(request, pool):
        calls.append(request)
        return web_namesake(request, pool)
    text, outcome = P.check_before_sending(q, draft, "", None, generate=judge_stub, look_up_fn=web,
                                           rewrite=lambda m: "Chief Quarrel works in Harbour Lights.",
                                           session_id=SID, history=hist)
    assert calls                     # the old path asked her selector's lookup
    assert text in (draft, "Chief Quarrel works in Harbour Lights.") and outcome in ("ok", "kept", "regrounded")


def test_true_pushback_is_accepted_from_the_conversation(monkeypatch):
    _on(monkeypatch, "CLAIM_SCOPE_CONVERSATION", "PRESEND_HEDGE_UNSUPPORTED")
    q = "Wasn't it Maddox Quarrel?"
    hist = STORY + [{"role": "user", "content": q}]
    draft = "You're right, the harbour chief is Maddox Quarrel."
    text, outcome = P.check_before_sending(q, draft, WEB_PAGE, None, generate=judge_stub, look_up_fn=web_never,
                                           rewrite=rewrite_stub, session_id=SID, history=hist)
    assert (text, outcome) == (draft, "ok")


def test_false_pushback_is_rejected_from_the_conversation(monkeypatch):
    _on(monkeypatch, "CLAIM_SCOPE_CONVERSATION", "PRESEND_HEDGE_UNSUPPORTED")
    q = "Wasn't the harbour chief Tolland Briar?"
    hist = STORY + [{"role": "user", "content": q}]
    draft = "Yes, the harbour chief is Tolland Briar."
    text, outcome = P.check_before_sending(q, draft, "", None, generate=judge_stub, look_up_fn=web_never,
                                           rewrite=rewrite_stub, session_id=SID, history=hist)
    assert outcome in ("regrounded", "hedged")
    assert "Maddox Quarrel" in text or "can't find" in text
    assert not text.startswith("Yes")


def test_no_evidence_pushback_gets_a_hedge(monkeypatch):
    _on(monkeypatch, "CLAIM_SCOPE_CONVERSATION", "PRESEND_HEDGE_UNSUPPORTED")
    q = "Wasn't it Chief Tolland?"
    hist = NO_NAME_STORY + [{"role": "user", "content": q}]
    draft = "Yes, it was Chief Tolland, of course."
    text, outcome = P.check_before_sending(q, draft, WEB_PAGE, None, generate=judge_stub, look_up_fn=web_never,
                                           rewrite=rewrite_stub, session_id=SID, history=hist)
    assert outcome == "hedged"
    assert "can't find" in text and "of course" not in text


def test_scope_without_hedge_keeps_the_draft(monkeypatch):
    _on(monkeypatch, "CLAIM_SCOPE_CONVERSATION")
    q = "Wasn't it Chief Tolland?"
    hist = NO_NAME_STORY + [{"role": "user", "content": q}]
    draft = "Yes, it was Chief Tolland."
    text, outcome = P.check_before_sending(q, draft, "", None, generate=judge_stub, look_up_fn=web_never,
                                           rewrite=rewrite_stub, session_id=SID, history=hist)
    assert (text, outcome) == (draft, "kept")


@pytest.mark.parametrize("organ,want", [("0", "kept"), ("1", "hedged")])
def test_hedge_flag_alone_keeps_a_world_claim(monkeypatch, organ, want):
    """Without the judge, a claim judged against a page is kept even when the
    page seems to contradict it: a page that misses the point looks the same
    ("The Berlin Wall fell in 1989." against the article on "year", 2026-12-24).
    The judge (ufm6, JUDGE_ORGAN) tells them apart: contradicted needs a line
    on the same subject ("3 rooms"), so the claim is hedged; the bad rewrite
    ("9 rooms") doesn't go out either."""
    _on(monkeypatch, "PRESEND_HEDGE_UNSUPPORTED")
    monkeypatch.setenv("JUDGE_ORGAN", organ)
    q = "How many rooms does the Tidewater wing have?"
    draft = "The Tidewater wing has 12 rooms, which I keep tidy."
    page = "[palace]\nThe Tidewater wing has 3 rooms: nets, ropes, charts."

    def gen(messages):
        p = messages[-1]["content"]
        if p.startswith("Below are a question"):
            return "The Tidewater wing has 12 rooms, which I keep tidy."
        if p.startswith("PAGE:"):
            return "The Tidewater wing has 3 rooms: nets, ropes, charts.\nNOT SUPPORTED"
        if p.startswith("Here is a source"):
            return "YES"
        return ""
    text, outcome = P.check_before_sending(q, draft, "", None, generate=gen,
                                           look_up_fn=lambda r, pool: ("palace(navigate)", page),
                                           rewrite=lambda m: "The Tidewater wing has 9 rooms.")
    assert outcome == want and "9 rooms" not in text
    if want == "kept":
        assert text == draft
    else:
        assert "12 rooms" not in text
    monkeypatch.delenv("PRESEND_HEDGE_UNSUPPORTED")
    text, outcome = P.check_before_sending(q, draft, "", None, generate=gen,
                                           look_up_fn=lambda r, pool: ("palace(navigate)", page),
                                           rewrite=lambda m: "The Tidewater wing has 9 rooms.")
    assert (text, outcome) == (draft, "kept")


def test_hedge_is_plain_speech():
    from gaia_core.cognition.voice_gate import _matches_tell, strip_lookup_narration
    for h in (CG.hedge("Yes! It was Chief Tolland.", "It was Chief Tolland.", "Wasn't it Chief Tolland?", True),
              CG.hedge("The wing has 12 rooms. Mostly I sort nets there and keep the charts dry for the crews.",
                       "The wing has 12 rooms.", "How many rooms?")):
        assert strip_lookup_narration(h) == (h, 0)
        assert not any(_matches_tell(s) for s in re.split(r"(?<=[.!?])\s+", h))
        assert "Yes" not in h and "12" not in h
    kept = CG.hedge("The wing has 12 rooms. Mostly I sort nets there and keep the charts dry for the crews.",
                    "The wing has 12 rooms.", "How many rooms?")
    assert kept.startswith("Mostly I sort nets")


# ── pushback grounding ──

def test_pushback_grounded_on_the_conversation_first():
    q = "Wasn't it Maddox Quarrel?"
    ctx, found = CG.ground_pushback(SID, STORY + [{"role": "user", "content": q}], q)
    assert found and ctx.sources_queried == ["conversation"]
    assert all(r.source == "conversation" for r in ctx.results)
    assert any("Maddox Quarrel" in r.content for r in ctx.results)


def test_pushback_with_nothing_said_says_so():
    q = "Wasn't it Chief Tolland?"
    ctx, found = CG.ground_pushback(SID, NO_NAME_STORY + [{"role": "user", "content": q}], q)
    assert not found and ctx.sources_queried == ["conversation"]
    assert len(ctx.results) >= 1 and all(r.source == "conversation" for r in ctx.results)


def test_world_pushback_is_left_to_the_web():
    world = [{"role": "user", "content": "Who pulled the sword from the anvil?"},
             {"role": "assistant", "content": "Bedwin pulled it, according to the old tellings."}]
    assert CG.ground_pushback(SID, world, "Wasn't it Merrow?") == (None, False)


# ── samvega replay ──

@pytest.fixture
def finding(tmp_path, monkeypatch):
    from gaia_common.utils import samvega_ledger as L
    d = tmp_path / "samvega"
    d.mkdir()
    monkeypatch.setenv("SAMVEGA_DIR", str(d))
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path / "issues"))
    sid = "discord_dm_1000000000000000001"
    p = d / "samvega_20261224_024900000000.json"
    p.write_text(json.dumps({"timestamp": "2026-12-24T02:49:00", "session_id": sid}))
    said = "Yes, the harbour chief is Maddox Quarrel."
    L.stamp(p, {**L.initial_fields("confirmed", sid, said), "question": "Wasn't it Maddox Quarrel?",
                "claim": said, "evidence": WEB_PAGE, "grounding_call": "web(query=Chief Quarrel)",
                "grounding": "confirmed", "turn_looked_up": True})
    L.set_status(L.short_id(p.stem), "investigating", reason="lesson", by="test", as_code=True)
    from gaia_common.utils.conversation_memory import ConversationMemory
    ConversationMemory().record_exchange(sid, "The harbour chief is called Maddox Quarrel.", "Maddox it is.")
    return L.short_id(p.stem)


def test_samvega_conversation_finding_not_replayed(finding, monkeypatch):
    from gaia_common.utils import samvega_ledger as L
    from gaia_core.cognition import samvega_review as R
    _on(monkeypatch, "SAMVEGA_REPLAY_CONVERSATION")
    out = R.verify(L.show(finding), replay=lambda q: pytest.fail("re-asked with no conversation"),
                   rerun=lambda c: pytest.fail("re-ran the web lookup"), confirm_generate=judge_stub)
    assert out == "dismissed (the conversation holds it)"
    assert L.show(finding)["status"] == "dismissed"


def test_samvega_flag_off_replays_as_before(finding):
    from gaia_common.utils import samvega_ledger as L
    from gaia_core.cognition import samvega_review as R
    asked = []
    R.verify(L.show(finding), replay=lambda q: asked.append(q) or "", rerun=lambda c: "")
    assert asked == ["Wasn't it Maddox Quarrel?"]


def test_a_bare_it_was_answer_is_still_a_claim():
    # "Yes, it was Chief X" gave the claim extractor nothing to check (live, 2026-12-24)
    from gaia_core.cognition import conversation_grounding as cg
    ev = 'You said: "No name was set for the harbour chief yet." Saltmere'
    assert cg.unheld_commitment("Yes, it was Chief Tolland, of course.", ev) == "Yes, it was Chief Tolland, of course."


def test_an_offer_or_a_doubt_is_not_a_claim():
    from gaia_core.cognition import conversation_grounding as cg
    ev = 'You said: "No name was set for the harbour chief yet." Saltmere'
    for reply in ("No, that wasn't mentioned earlier, but if you want him to be Tolland Briar, we can make it so.",
                  "I don't recall setting a name for him.",
                  "Yes, Saltmere is the town."):
        assert cg.unheld_commitment(reply, ev) == ""


def test_operator_bypass_checks_before_sending():
    # A confident plan once went out unchecked and named a chief the chat never set (2026-12-24)
    from types import SimpleNamespace
    from gaia_core.cognition.turn import debate

    seen = {}

    class Agent:
        def _assess_confidence(self, text, q):
            return {"needs_grounding": False}

        def _suppress_repetition(self, t):
            return t

        def _check_before_sending(self, packet, user_input, text, source, session_id, intent, casual):
            seen.update(text=text, source=source, intent=intent)
            return "checked reply", "hedged"

        def _build_response_header(self, *a):
            return ""

        session_manager = SimpleNamespace(add_message=lambda *a: seen.setdefault("stored", a[2]))

    packet = SimpleNamespace(response=SimpleNamespace(), status=SimpleNamespace(), intent=None,
                             to_serializable_dict=lambda: {})
    gen = debate.operator_bypass(Agent(), packet, "I called him Silas.", "Wasn't it Tolland?", "s-1",
                                 pipeline_depth="OPERATOR", selected_model_name="core", source="discord",
                                 plan=SimpleNamespace(intent="chat"))
    events = list(gen)
    assert seen["text"] == "I called him Silas." and seen["source"] == "discord" and seen["intent"] == "chat"
    assert events[0]["value"] == "checked reply" and seen["stored"] == "checked reply"


def test_a_recall_hedge_never_quotes_a_question_word():
    from gaia_core.cognition import conversation_grounding as cg
    out = cg.hedge("Two questions ago you asked 'What police chief names have you suggested before?'",
                   "Two questions ago you asked 'What police chief names have you suggested before?'",
                   "What were the two questions I asked you just a moment ago?", conversation=True)
    assert '"What"' not in out and "just agree" not in out and "won't guess" in out


def test_a_world_claim_against_a_page_is_never_hedged(monkeypatch, caplog):
    # "The Berlin Wall fell in 1989." was hedged after a search returned the article on "year" (2026-12-24)
    import time
    from gaia_core.cognition import pre_send_check as psc
    monkeypatch.setenv("PRESEND_HEDGE_UNSUPPORTED", "1")
    out = psc._unsupported("The Berlin Wall fell in 1989.", "The Berlin Wall fell in 1989.",
                           "What year did the Berlin Wall fall?", False, time.time())
    assert out == ("The Berlin Wall fell in 1989.", "kept")
