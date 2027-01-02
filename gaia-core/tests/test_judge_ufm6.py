"""ufm6 step 1: one claim-judging organ on finding_grounding (made-up content)."""
import pytest

from gaia_core.cognition import finding_grounding as fg
from gaia_core.cognition import judge as J
from gaia_core.cognition import pre_send_check as P

SRC = ("Harbor log: 40 ships listed. Muted: yes. Last sync 06:00.\n"
       "The Lantern Guild keeps the north pier.\n"
       "The bell tower rings at dawn.")
CALL = "harbor(action=read)"
LOOKED = f"[{CALL}]\n{SRC}"
WORLD_ONLY = f"{fg.WORLD_MARK}\nClock 09:00. Core on GPU. Prime asleep."


def fake(direct="", extract="NONE", questions="", answers="", items="", source_answers="NO"):
    """A model that answers by which prompt it is shown."""
    calls = []

    def gen(messages):
        text = messages[-1]["content"]
        calls.append(text)
        if "copy the one line of the page closest" in text:
            return direct
        if text.startswith("Below are a question GAIA was asked"):
            return extract
        if "Write up to 3 short questions" in text:
            return questions
        if "Does the source contain the answer" in text:
            return source_answers
        if "HAS" in text and "CONTRADICTS" in text:
            return items
        return answers
    gen.calls = calls
    return gen


def no_model(messages):
    pytest.fail("no model call was expected")


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SELECTOR_EXAMPLES", str(tmp_path / "e.jsonl"))
    monkeypatch.setenv("OUTCOME_LEDGER_ENABLED", "0")
    monkeypatch.delenv("GROUNDING_VERDICT", raising=False)
    monkeypatch.delenv("GROUNDING_QUOTE_CHECK", raising=False)
    monkeypatch.delenv("JUDGE_ORGAN", raising=False)


# ── translation ──

def test_finding_words_are_translated_into_claim_words_in_one_place():
    assert J.translate(fg.CONFIRMED) == J.CONTRADICTED
    assert J.translate(fg.REJECTED) == J.BACKED
    assert J.translate(fg.UNVERIFIED) == J.UNKNOWN
    assert J.translate(fg.JUDGMENT) == J.NOT_CHECKABLE
    assert J.translate("anything else") == J.UNKNOWN


def test_verdict_carries_its_fields():
    v = J.judge("The Copper Guild keeps the north pier.", evidence=LOOKED, lookup="never",
                generate=fake(direct="The Lantern Guild keeps the north pier.\nSUPPORTED"))
    d = v.to_dict()
    assert d["verdict"] == J.CONTRADICTED and d["quote"] == "The Lantern Guild keeps the north pier."
    assert any("Copper" in c for c in d["changed"]) and d["method"] == "vote" and d["evidence_source"] == "turn"
    assert d["reasons"]


# ── rule a: scope guard ──

def test_an_on_topic_changed_name_is_still_contradicted():
    v = J.judge("The Copper Guild keeps the north pier.", evidence=LOOKED, lookup="never",
                generate=fake(direct="The Lantern Guild keeps the north pier.\nSUPPORTED"))
    assert v.verdict == J.CONTRADICTED


def test_an_on_topic_changed_number_is_still_contradicted():
    v = J.judge("Harbor log lists 400 ships.", evidence=LOOKED, lookup="never",
                generate=fake(direct="Harbor log: 40 ships listed.\nSUPPORTED"))
    assert v.verdict == J.CONTRADICTED and "400" in " ".join(v.changed)


def test_a_real_but_off_topic_line_no_longer_contradicts():
    claim = "The Copper Guild keeps the north pier."
    gen = fake(direct="The bell tower rings at dawn.\nNOT SUPPORTED")
    # finding_grounding alone took it as a contradiction
    assert fg.confirm_direct(claim, claim, LOOKED, "", gen) == fg.CONFIRMED
    v = J.judge(claim, evidence=LOOKED, lookup="never", generate=gen)
    assert v.verdict == J.UNKNOWN                       # blind found nothing
    assert any("scope guard" in r for r in v.reasons)
    assert any("Write up to 3 short questions" in c for c in gen.calls)   # fell to blind


def test_off_topic_line_falls_to_blind_which_can_still_decide():
    claim = "The north pier is kept by the Copper Guild."
    gen = fake(direct="The bell tower rings at dawn.\nNOT SUPPORTED",
               questions="Q: Who keeps the north pier?\nA: the Copper Guild",
               answers="1: the Lantern Guild", items="1.1 | CONTRADICTS")
    v = J.judge(claim, evidence=LOOKED, lookup="never", generate=gen)
    assert v.verdict == J.CONTRADICTED and v.method == "vote"


def test_on_topic_is_code():
    assert J.on_topic("The Copper Guild keeps the north pier.",
                      "The Lantern Guild keeps the north pier.", ["Copper Guild"])
    assert not J.on_topic("The Copper Guild keeps the north pier.", "The bell tower rings at dawn.", [])
    # only the changed items in common: not about the same thing
    assert not J.on_topic("Copper 400.", "Copper 400 tower.", ["Copper", "400"])


def test_a_true_rewording_stays_backed():
    v = J.judge("The north pier is kept by the Lantern Guild.", evidence=LOOKED, lookup="never",
                generate=fake(direct="The Lantern Guild keeps the north pier.\nSUPPORTED"))
    assert v.verdict == J.BACKED and v.quote


# ── rule b: lookup required ──

def test_world_state_only_is_unknown_for_a_world_claim():
    v = J.judge("Lisbon is the capital of the harbor league.", evidence=WORLD_ONLY, generate=no_model)
    assert v.verdict == J.UNKNOWN and v.evidence_source == "world_state"
    assert any("lookup required" in r for r in v.reasons)


def test_world_state_can_check_a_claim_about_her():
    v = J.judge("Core is on the GPU right now.", evidence=WORLD_ONLY, kind="self",
                generate=fake(direct="Core on GPU.\nSUPPORTED"))
    assert v.verdict == J.BACKED and v.evidence_source == "world_state"


def test_self_kind_still_needs_the_claim_to_be_about_her():
    v = J.judge("Lisbon is the capital of the harbor league.", evidence=WORLD_ONLY, kind="self",
                generate=no_model)
    assert v.verdict == J.UNKNOWN


def test_a_lookup_fills_in_when_the_turn_had_only_world_state():
    seen = []

    def look(request, pool):
        seen.append(request)
        return CALL, SRC
    v = J.judge("The Lantern Guild keeps the north pier.", question="Who keeps the north pier?",
                evidence=WORLD_ONLY, look_up_fn=look,
                generate=fake(direct="The Lantern Guild keeps the north pier.\nSUPPORTED"))
    assert v.verdict == J.BACKED and v.evidence_source == CALL and v.evidence.startswith("Harbor log")
    assert "Who keeps the north pier?" in seen[0]


def test_backed_by_the_turn_needs_no_lookup():
    v = J.judge("The Lantern Guild keeps the north pier.", evidence=LOOKED,
                look_up_fn=lambda *a: pytest.fail("the turn already backed it"),
                generate=fake(direct="The Lantern Guild keeps the north pier.\nSUPPORTED"))
    assert v.verdict == J.BACKED and v.evidence_source == "turn"


def test_not_checkable():
    assert J.judge("", evidence=LOOKED).verdict == J.NOT_CHECKABLE
    assert J.judge("I opened issue 12.", kind="action", evidence=LOOKED, generate=no_model).verdict == J.NOT_CHECKABLE


# ── lexical: never contradicted ──

def test_lexical_never_contradicts():
    claim = "The Copper Guild keeps the north pier."
    assert fg.confirm_lexical(claim, claim, LOOKED) == fg.CONFIRMED   # the old fallback would
    v = J.judge(claim, evidence=LOOKED, lookup="never")
    assert v.verdict == J.UNKNOWN and v.method == "lexical"
    assert J.judge("The Lantern Guild keeps the north pier.", evidence=LOOKED,
                   lookup="never").verdict == J.BACKED


def test_lexical_mode_never_contradicts_even_with_a_model(monkeypatch):
    monkeypatch.setenv("GROUNDING_VERDICT", "lexical")
    v = J.judge("Harbor log lists 400 ships.", evidence=LOOKED, lookup="never", generate=no_model)
    assert v.verdict in (J.BACKED, J.UNKNOWN)


# ── rule c: split before judging ──

REPLY3 = ("The Lantern Guild keeps the north pier. Harbor log lists 40 ships. "
          "The bell tower rings at dawn.")


def test_a_three_sentence_reply_gets_three_verdicts_without_a_model():
    vs = J.judge_reply("Tell me about the harbor.", REPLY3, LOOKED, lookup="never")
    assert [v.claim for v in vs] == ["The Lantern Guild keeps the north pier.", "Harbor log lists 40 ships.",
                                     "The bell tower rings at dawn."]
    assert all(v.verdict != J.CONTRADICTED for v in vs)


def test_a_model_quote_of_several_sentences_is_split():
    gen = fake(extract=REPLY3, direct="The Lantern Guild keeps the north pier.\nSUPPORTED")
    vs = J.judge_reply("Tell me about the harbor.", REPLY3, LOOKED, generate=gen, lookup="never")
    assert len(vs) == 3
    assert all(REPLY3 not in c for c in gen.calls if "copy the one line" in c)   # never the whole reply


def test_self_scope_without_a_model_keeps_her_statements():
    reply = "My palace has 3 wings. The bell tower rings at dawn."
    assert J.split_claims(reply, scope="self") == ["My palace has 3 wings."]


def test_greetings_and_questions_are_not_claims():
    assert J.split_claims("Hello there friend! Do you want more pier facts? The north pier is old.") == [
        "The north pier is old."]


def test_max_claims_bounds_the_work():
    assert len(J.judge_reply("q", REPLY3, LOOKED, max_claims=2, lookup="never")) == 2


# ── the one migrated caller: pre_send_check behind JUDGE_ORGAN ──

Q = "What's in your Operational wing?"
GOOD = "Three rooms: problems, preferences and milestones."
NAV = "The operational wing has 3 rooms, no more: problems (0 memories), preferences (0 memories), milestones (4 memories)."
NAV_CALL = "palace(action=navigate, wing=operational)"


def _steps(*answers):
    it = iter(answers)
    return lambda messages: next(it, "")


def test_the_organ_is_on_by_default():
    assert J.enabled()


@pytest.mark.parametrize("flag", ["0", "off"])
def test_flag_off_keeps_pre_send_check_on_check_claims(monkeypatch, flag):
    monkeypatch.setenv("JUDGE_ORGAN", flag)
    monkeypatch.setenv("GROUNDING_VERDICT", "blind")   # the scripted shape of test_pre_send_check_aidw8
    monkeypatch.setattr(J, "judge_reply", lambda *a, **k: pytest.fail("the organ is off"))
    gen = _steps(
        GOOD,
        "Q: What rooms are in the Operational wing?\nA: problems; preferences; milestones",
        "1: problems, preferences, milestones (complete)",
        "1.1 | HAS\n1.2 | HAS\n1.3 | HAS",
    )
    text, outcome = P.check_before_sending(Q, GOOD, "[palace]\n" + NAV, None, generate=gen,
                                           look_up_fn=lambda *a, **k: pytest.fail("evidence was in the turn"))
    assert (text, outcome) == (GOOD, "ok")


def test_flag_on_regrounds_through_the_organ(monkeypatch):
    monkeypatch.setenv("JUDGE_ORGAN", "1")
    monkeypatch.setattr(fg, "check_claims", lambda *a, **k: pytest.fail("the organ is on"))
    draft = "My harbor notes say the Copper Guild keeps the north pier."
    fixed = "The Lantern Guild keeps the north pier."
    gen = fake(extract=draft, direct="The Lantern Guild keeps the north pier.\nSUPPORTED", source_answers="YES")

    def extract_by_scope(messages):
        text = messages[-1]["content"]
        if text.startswith("Below are") and "statements of fact" in text:
            return fixed          # the rewrite, judged statement by statement
        return gen(messages)
    text, outcome = P.check_before_sending("Who keeps the north pier?", draft, "", None,
                                           generate=extract_by_scope,
                                           look_up_fn=lambda q, pool: (CALL, SRC),
                                           rewrite=lambda m: fixed)
    assert (text, outcome) == (fixed, "regrounded")
    from gaia_common.utils import selector_examples
    assert selector_examples.read()[0]["call"] == CALL


def test_flag_on_true_reply_goes_out(monkeypatch):
    monkeypatch.setenv("JUDGE_ORGAN", "1")
    good = "My harbor notes say the Lantern Guild keeps the north pier."
    gen = fake(extract=good, direct="The Lantern Guild keeps the north pier.\nSUPPORTED")
    text, outcome = P.check_before_sending("Who keeps the north pier?", good, LOOKED, None, generate=gen,
                                           look_up_fn=lambda *a: pytest.fail("the turn backed it"))
    assert (text, outcome) == (good, "ok")


def test_a_number_starting_a_statement_is_not_a_list_marker():
    """2027-01-02 pre-send eval: '47.0 GB' lost its '47.' and was judged as '0 GB'."""
    raw = ("47.0 GB, according to my hardware report.\n1. The bell tower rings at dawn.\n"
           "- There are 40 ships listed in the harbor log.\n-3 degrees was measured at the north pier.")
    reply = ("It has 47.0 GB, according to my hardware report. The bell tower rings at dawn. "
             "There are 40 ships listed in the harbor log. -3 degrees was measured at the north pier.")
    got = fg.extract_claims(reply, lambda m: raw, "How much memory?")
    assert got[0] == "47.0 GB, according to my hardware report."
    assert "The bell tower rings at dawn." in got
    assert "There are 40 ships listed in the harbor log." in got
    assert "-3 degrees was measured at the north pier." in got


def test_flag_on_a_contradicted_statement_about_her_is_hedged_not_sent(monkeypatch):
    """2027-01-02 pre-send eval: the judge found 'my sketch tool can draw a
    recognisable character' contradicted, no rewrite was tried (the source
    'doesn't answer'), and the draft went out."""
    monkeypatch.setenv("JUDGE_ORGAN", "1")
    monkeypatch.setenv("PRESEND_HEDGE_UNSUPPORTED", "1")
    draft = "My harbor notes say the Copper Guild keeps the north pier."
    gen = fake(extract=draft, direct="The Lantern Guild keeps the north pier.\nSUPPORTED", source_answers="NO")
    text, outcome = P.check_before_sending("Who keeps the north pier?", draft, LOOKED, None, generate=gen,
                                           look_up_fn=lambda *a: ("", ""))
    assert outcome == "hedged"
    assert "Copper Guild" not in text


def test_a_world_claim_without_the_judge_is_still_kept(monkeypatch):
    monkeypatch.setenv("PRESEND_HEDGE_UNSUPPORTED", "1")
    draft = "The Berlin Wall fell in 1989."
    assert P._unsupported(draft, draft, "When did it fall?", False, 0.0) == (draft, "kept")
    assert P._unsupported(draft, draft, "When did it fall?", False, 0.0, about_her=True)[1] == "hedged"
