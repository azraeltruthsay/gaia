"""She checks what she says about herself before she says it (aidw.8,
GROUNDED_SPEECH.md part B).

A deliberated reply is complete before it is sent (the answer checks —
page, computation, arithmetic — already run there). Before it goes out:

  1. Core lists the statements in it that describe herself (C1's
     extraction), and each is checked against the turn's evidence or, if
     that doesn't cover it, against what her selector would look up for the
     question (read-only) — by the blind check (aidw.11/.12).
  2. If one is contradicted, one grounding round: she answers the question
     again from that evidence (the lookup-turn shape) and the new answer is
     checked against it too. If it holds, the new answer is what goes out;
     if not, the draft goes out and the audit after the turn (C1/C3) has it.
  3. Either way the question and the call that answers it become a selector
     example (A2): next time she looks first.

Runs only on person-facing turns that aren't social, and only while Core is
on the GPU: each check is a few model calls, ~1 s each there and many
seconds on the CPU. At most MAX_CLAIMS statements are checked, to bound
the wait. PRE_SEND_CHECK=0 turns it off. JUDGE_ORGAN=1 (default 0) judges
through judge.py (ufm6): statements split one by one, scope guard, lookup
required; the regrounded answer is judged statement by statement too.

fhp1 (conversation_grounding.py, default off): CLAIM_SCOPE_CONVERSATION
checks a claim about this conversation only against what was said here, and
PRESEND_HEDGE_UNSUPPORTED sends an honest hedge in place of a claim that
didn't hold when no rewrite did.
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Callable, Optional, Tuple

logger = logging.getLogger("GAIA.PreSendCheck")

MAX_CLAIMS = 2
PERSON_FACING = ("web", "discord")


def enabled() -> bool:
    return os.environ.get("PRE_SEND_CHECK", "1").lower() not in ("0", "false", "no", "off")


def applies(source: str, session_id: str, intent: str, question: str, casual: bool,
            about_her_picture: bool = False) -> bool:
    """Person-facing (or a Samvega replay, so verification sees what people
    see), not social, not empty. A reply about a picture she made is checked
    whatever the turn's intent (idr0.1.1: 'is it how you wanted it to look?'
    is chat, and she invented what it showed)."""
    if not enabled() or not (question or "").strip():
        return False
    if source not in PERSON_FACING and not (session_id or "").startswith("samvega-replay-"):
        return False
    if about_her_picture:
        return True
    if casual:
        return False
    try:
        # 751u: answered from the people record, by who is asking, which no
        # lookup can see. "He's my engineering mentor" was checked against
        # palace(recall Andy), the web's Andys, and regrounded into them.
        from gaia_common.utils.people import people_answer
        from gaia_core.cognition.nlu.intent_detection import is_about_asker
        if people_answer(question) or is_about_asker(question):
            return False
    except Exception:
        pass
    try:
        from gaia_core.utils.prompt_builder import TOOL_FREE_INTENTS, is_social_turn
        i = (intent or "").lower()
        if i in TOOL_FREE_INTENTS or is_social_turn(i, question):
            return False
    except Exception:
        pass
    return True


def check_before_sending(question: str, reply: str, evidence: str, model_pool, *,
                         generate: Optional[Callable] = None, look_up_fn: Optional[Callable] = None,
                         rewrite: Optional[Callable] = None, session_id: str = "",
                         history=None) -> Tuple[str, str]:
    """Returns (text to send, outcome): outcome is one of skipped, ok,
    regrounded, kept (contradicted, but no rewrite held up), hedged (the
    same, and the hedge went out in place of the claim: fhp1,
    PRESEND_HEDGE_UNSUPPORTED)."""
    from gaia_core.cognition import conversation_grounding as cg
    from gaia_core.cognition import finding_grounding as fg
    t0 = time.time()
    if generate is None:
        generate = fg._core_generate(model_pool)
        if generate is None:
            return reply, "skipped"          # Core off the GPU
    if not (reply or "").strip():
        return reply, "skipped"
    # fhp1: a claim about this conversation ("Wasn't it Chief Maddox?" in
    # their story) is checked only against what was said here; the web's
    # namesakes neither back nor contradict it (CLAIM_SCOPE_CONVERSATION).
    scoped = cg.scope_enabled() and cg.conversation_scoped(question, "", history)
    if cg.scope_enabled():
        look_up_fn = cg.conversation_look_up(session_id, history, fallback=look_up_fn or fg.look_up,
                                             question=question, draft=reply)
        if scoped:
            evidence = cg.conversation_evidence(session_id, question, history, exclude=(question, reply))
            logger.info("Pre-send check: a claim about this conversation; checked against what was said "
                        "here (%s)", "found" if evidence else "nothing on it")
    # Her picture's facts are judged by check_claims' picture branch (idr0.1.1:
    # what isn't drawn is absent); the organ doesn't judge pictures yet.
    organ = None if scoped or fg.PICTURE_MARK in (evidence or "") else _judge_organ()
    if organ is not None:
        # ufm6 step 1 (JUDGE_ORGAN=1): the one claim-judging organ, same shape.
        verdicts = organ.judge_reply(question, reply, evidence, scope="self", max_claims=MAX_CLAIMS,
                                     generate=generate, look_up_fn=look_up_fn, model_pool=model_pool,
                                     stop_on_contradicted=True)
        results = [{"claim": v.claim, "status": fg.CONFIRMED if v.verdict == organ.CONTRADICTED else v.verdict,
                    "call": v.evidence_source if v.evidence else "", "evidence": v.evidence}
                   for v in verdicts]
    else:
        results = fg.check_claims(question, reply, evidence, model_pool, generate=generate,
                                  look_up_fn=look_up_fn, max_claims=MAX_CLAIMS, stop_on_confirmed=True,
                                  scope="all" if scoped else "self")
    wrong = [r for r in results if r["status"] == fg.CONFIRMED]
    if not wrong and cg.scope_enabled():
        # Nothing said here holds the name she gave: nothing to reground from.
        bare = [r for r in results if r["status"] == fg.UNVERIFIED and (scoped or r.get("call") == cg.CALL_LABEL)
                and cg.not_held(r["claim"], f"{evidence}\n{r.get('evidence') or ''}")]
        if bare:
            r = bare[0]
            logger.info("Pre-send check: \"%s\" names what wasn't said in this conversation, %.1fs",
                        r["claim"][:80], time.time() - t0)
            return _unsupported(reply, r["claim"], question, True, t0)
    if not wrong and not results and scoped:
        # No statement came out of the draft, though it may still state a name
        # as fact ("Yes, it was Chief X."): check its names against what was said.
        stated = cg.unheld_commitment(reply, evidence)
        if stated:
            logger.info("Pre-send check: \"%s\" states what wasn't said in this conversation, %.1fs",
                        stated[:80], time.time() - t0)
            return _unsupported(reply, stated, question, True, t0)
    if not wrong:
        logger.info("Pre-send check: ok (%d statement(s), %.1fs)", len(results), time.time() - t0)
        return reply, "ok"
    r = wrong[0]
    call, ev = r.get("call") or "", r.get("evidence") or evidence
    _remember(question, call, session_id)
    # Regrounding needs a source that answers the question. Her tool list
    # says which tools exist, not which she uses most; rewritten from it,
    # "the ones I reach for most are [all 17]" passed the check (2026-11-22).
    # Asked of the source alone, no claim shown: nothing to agree with.
    # idr0.1.1: her picture's facts are complete by construction, so they
    # answer what is in it, absence included ("is there a heron?": no).
    picture = call == fg.PICTURE_CALL
    if not picture and not source_answers(question, ev, generate):
        logger.info("Pre-send check: \"%s\" didn't hold up, but %s doesn't answer the question; draft kept "
                    "for the audit, %.1fs", r["claim"][:80], call or "the evidence", time.time() - t0)
        return _unsupported(reply, r["claim"], question, scoped or call == cg.CALL_LABEL, t0,
                            about_her=organ is not None)
    try:
        from gaia_common.utils.tool_call_parser import tool_answer_messages
        new = ((rewrite or generate)(tool_answer_messages(question, call or "the lookup", ev)) or "").strip()
    except Exception:
        logger.debug("Pre-send check: rewrite failed", exc_info=True)
        new = ""
    new = re.sub(r"^\s*\[[^\]\n]{1,40}\]\s*", "", new).strip()
    if new and not _rewrite_contradicted(organ, question, new, ev, generate) and not (
            (scoped or call == cg.CALL_LABEL) and cg.not_held(new, ev)):
        logger.info("Pre-send check: regrounded from %s (\"%s\" didn't hold up), %.1fs",
                    call or "the evidence", r["claim"][:80], time.time() - t0)
        return new, "regrounded"
    logger.info("Pre-send check: \"%s\" didn't hold up and no rewrite did; draft kept for the audit, %.1fs",
                r["claim"][:80], time.time() - t0)
    if picture:
        return _picture_unsupported(reply, r, ev, question, t0)
    return _unsupported(reply, r["claim"], question, scoped or call == cg.CALL_LABEL, t0,
                            about_her=organ is not None)


def _picture_unsupported(reply: str, r: dict, ev: str, question: str, t0: float) -> Tuple[str, str]:
    """A statement about her picture that its facts contradict, with no
    rewrite that held: the claim gives way to what is drawn (under the same
    flag as the conversation hedge). The facts are complete, as the chat
    record is, so this isn't a page that merely doesn't say it."""
    from gaia_core.cognition import conversation_grounding as cg
    from gaia_core.cognition import finding_grounding as fg
    if not cg.hedge_enabled():
        return reply, "kept"
    line = fg.picture_line(r.get("absent") or "such thing", ev)
    if fg.leading(r.get("absent") or "", question):
        # Asked about the heron as if it were there, the rest of the draft is
        # about it too ("Its feathers ... As the sun sets behind it", 2026-12-30).
        logger.info("Pre-send check: hedged in place of \"%s\" (her picture; the question took it to be there), "
                    "%.1fs", r["claim"][:80], time.time() - t0)
        return line, "hedged"
    rest = cg._without(reply, r["claim"])
    # Every sentence the facts contradict goes, not only the first one found.
    sentences = re.split(r"(?<=[.!?])\s+", rest.strip())
    # "it" after the caught sentence is the thing it named ("The heron is
    # standing still ... Its feathers are a pale gold").
    about = f"{question}\n{r['claim']}"
    rest = " ".join(x for x in sentences if x and not fg.picture_absent(x, ev, about, reply))
    # What she said that holds stays, even a short "I see a dark circle".
    text = line if len(cg._content(rest)) < 3 else f"{rest}\n\n{line}"
    logger.info("Pre-send check: hedged in place of \"%s\" (her picture), %.1fs", r["claim"][:80], time.time() - t0)
    return text, "hedged"


def _unsupported(reply: str, claim: str, question: str, conversation: bool, t0: float,
                 about_her: bool = False) -> Tuple[str, str]:
    """fhp1: a claim that didn't hold, with no rewrite that did, isn't sent
    (PRESEND_HEDGE_UNSUPPORTED): what she can say honestly goes out instead,
    and the draft stays on record for the audit. Off: the draft goes out."""
    from gaia_core.cognition import conversation_grounding as cg
    if not cg.hedge_enabled():
        return reply, "kept"
    if not conversation and not about_her:
        # A claim about the world, judged against a search page: a page that
        # doesn't say it isn't evidence against it ("The Berlin Wall fell in
        # 1989.", checked against the article on the word "year", was hedged
        # live, 2026-12-24). The chat is a record of what was said; a page isn't.
        logger.info("Pre-send check: \"%s\" isn't about this conversation; draft kept", claim[:80])
        return reply, "kept"
    # about_her (ufm6, JUDGE_ORGAN): a statement about herself the judge found
    # contradicted by a quoted line on the same subject from her own state or
    # tools, not a page that merely doesn't say it. The eval sent "my sketch
    # tool can draw a recognisable character" with its description saying
    # that is beyond it.
    text = cg.hedge(reply, claim, question, conversation=conversation)
    logger.info("Pre-send check: hedged in place of \"%s\", %.1fs", claim[:80], time.time() - t0)
    return text, "hedged"


def _judge_organ():
    """judge.py when JUDGE_ORGAN is on, else None (the check_claims path)."""
    try:
        from gaia_core.cognition import judge
        return judge if judge.enabled() else None
    except Exception:
        logger.debug("Pre-send check: judge organ unavailable", exc_info=True)
        return None


def _rewrite_contradicted(organ, question: str, new: str, ev: str, generate) -> bool:
    """Whether the regrounded answer is contradicted by the evidence it was
    written from. Without the organ, the whole answer is one claim (as
    before); with it, each of its statements is judged (rule c)."""
    from gaia_core.cognition import finding_grounding as fg
    if organ is not None:
        verdicts = organ.judge_reply(question, new, ev, scope="all", generate=generate, lookup="never")
        if verdicts:
            return any(v.verdict == organ.CONTRADICTED for v in verdicts)
        # No statement came out of the rewrite: judged whole, as before, never
        # sent unchecked ("The Tidewater wing has 9 rooms." against "3 rooms").
    return fg.confirm(new, new, ev, question, generate) == fg.CONFIRMED


def _remember(question: str, call: str, session_id: str = "") -> None:
    from gaia_common.utils.drill import is_drill_session
    from gaia_core.cognition.conversation_grounding import CALL_LABEL
    if not call or call == CALL_LABEL or is_drill_session(session_id):   # rdq1.2: a drill doesn't teach her selector
        return
    try:
        from gaia_common.utils import selector_examples
        from gaia_core.cognition.agent_core import _asker
        selector_examples.add(question, call, source="presend", who=_asker(session_id)[0])
    except Exception:
        logger.debug("Pre-send check: example not recorded", exc_info=True)



_ANSWERS_PROMPT = ("Here is a source and a question. Does the source contain the answer to the question "
                   "itself (not just related facts)? Answer YES or NO.\n\nSOURCE:\n{evidence}\n\n"
                   "QUESTION: {question}")


def source_answers(question: str, evidence: str, generate) -> bool:
    try:
        raw = generate([{"role": "user", "content": _ANSWERS_PROMPT.format(
            evidence=(evidence or "")[:3000], question=(question or "")[:400])}]) or ""
    except Exception:
        return False
    return raw.strip().upper().startswith("YES")
