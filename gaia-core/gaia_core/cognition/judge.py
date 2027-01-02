"""One claim-judging organ (ufm6, step 1).

Her truth-judging grew as separate pieces that don't share verdicts or
evidence (the hedge-triggered epistemic grounding in agent_core, rag's
epistemic_gate, finding_grounding, told_fact_checker's blind blanking,
pre_send_check, second_mind and the cross-tier audit). This module is the
one place a claim gets a verdict. It is built on finding_grounding (its
vote + quote check is the measured core) and adds what the groundwork map
found missing:

  judge(claim, question=, evidence=, kind=, lookup=, generate=) -> Verdict
  judge_reply(question, reply, evidence=, scope=, max_claims=, generate=)
      -> [Verdict]

Verdict words say what happened to the CLAIM (finding_grounding's words say
what happened to an auditor's finding, so CONFIRMED there means the claim
is contradicted). They are translated once, in `_WORDS`:

  backed         a line of the evidence holds it
  contradicted   the evidence has a line on it and it says otherwise
  unknown        nothing in the evidence speaks to it
  not_checkable  nothing to check (no claim, not her words, or a kind that
                 other code judges: action / arith / told, for now)

Rules beyond finding_grounding:
  a. Scope guard: a "contradicted" from the direct (quoted-line) path needs
     the quoted line to share a subject word with the claim beyond the
     changed names and numbers; otherwise the line is about something else
     and the blind check decides; if it finds nothing, "unknown".
  b. Lookup required: evidence that is only the world-state block can't
     speak to the world; it gives "unknown" unless the claim is about her
     (kind "self" and about_her()).
  c. Split before judging: judge_reply splits a reply into claims (a model
     extracts them; without one, sentences) and never judges a whole
     multi-sentence reply as one claim (that leaned contradicted, unmeasured).
  Without a model (lexical mode) a verdict may be backed or unknown, never
  contradicted: word overlap misses negation and trips on synonyms (aidw.11).

Migration plan (later steps; nothing else calls this yet):
  1. pre_send_check: judge_reply(scope="self") behind JUDGE_ORGAN (on by
     default since 2027-01-02, measured with scripts/presend_eval.py).
  2. finding_grounding.check_claims / samvega_review / samvega_amend: call
     judge() per finding; the audit's whole-reply confirm(new, new) becomes
     judge_reply. The cross-tier audit looks evidence up for the claim, not
     the question.
  3. agent_core's hedge-triggered epistemic grounding becomes a lookup
     trigger (lookup="always") whose results go through judge_reply;
     rag.epistemic_gate stops reading self-rated confidence.
  4. second_mind.unbacked / fill_blank and told_fact_checker's blanking share
     one blind fill-in; kinds action / arith / told route here as code paths.
  5. One per-turn verdict log read by audit, samvega and second_mind; a
     CPU / Prime judge path (measured) so her resting gear 2 isn't blind.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

from gaia_core.cognition import finding_grounding as fg

logger = logging.getLogger("GAIA.Judge")

BACKED, CONTRADICTED, UNKNOWN, NOT_CHECKABLE = "backed", "contradicted", "unknown", "not_checkable"
VERDICTS = (BACKED, CONTRADICTED, UNKNOWN, NOT_CHECKABLE)

# finding_grounding's statuses are about the finding; ours are about the claim.
_WORDS = {fg.CONFIRMED: CONTRADICTED, fg.REJECTED: BACKED, fg.UNVERIFIED: UNKNOWN,
          fg.JUDGMENT: NOT_CHECKABLE}

KINDS = ("auto", "self", "world", "action", "arith", "told")
_CODE_KINDS = frozenset({"action", "arith", "told"})   # judged by their own code (step 4)
LOOKUPS = ("never", "if_needed", "always")
MAX_CLAIMS = 4


def translate(status: str) -> str:
    """finding_grounding status -> verdict word."""
    return _WORDS.get(status, UNKNOWN)


def enabled() -> bool:
    """JUDGE_ORGAN: callers migrated behind it use this organ. On by default
    since 2027-01-02 (pre-send eval: 14 of 15 false replies caught, against 3,
    no false alarm on 15 true ones; JUDGE_ORGAN=0 restores check_claims)."""
    return os.environ.get("JUDGE_ORGAN", "1").lower() in ("1", "true", "yes", "on")


@dataclass
class Verdict:
    verdict: str
    claim: str = ""
    quote: str = ""                       # the line of the evidence the verdict rests on
    changed: List[str] = field(default_factory=list)   # names / numbers the line doesn't hold
    method: str = ""                      # direct | blind | vote | lexical | code | none
    evidence_source: str = ""             # the lookup call, "turn", "world_state" or ""
    reasons: List[str] = field(default_factory=list)
    evidence: str = ""                    # the lookup's text, when one ran (for regrounding)

    def to_dict(self) -> dict:
        return asdict(self)


# ── Rule a: the scope guard ─────────────────────────────────────────────────

def on_topic(claim: str, quote: str, changed: Optional[list] = None) -> bool:
    """Whether the quoted line is about what the claim is about: they share a
    content word once the changed names and numbers are set aside. Code, not
    a model: "The Copper Guild keeps the north pier" against "The Lantern
    Guild keeps the north pier" shares keeps/north/pier; against "The bell
    tower rings at dawn" it shares nothing, and that line can't contradict it."""
    gone = set()
    for item in changed or []:
        gone |= fg._stems(str(item))
        gone.add(str(item).lower())
    subject = {w for w in fg._stems(claim) if w not in gone and not re.fullmatch(r"[\d.,:]+", w)}
    return bool(subject & fg._stems(quote))


# ── Verdict paths ───────────────────────────────────────────────────────────

def _lexical(claim: str, evidence: str, question: str) -> Verdict:
    status = fg.confirm_lexical(claim, claim, evidence, question)
    if status == fg.CONFIRMED:
        # Word overlap can't tell a contradiction from a paraphrase or a
        # negation; it may only say the evidence lacks the words.
        return Verdict(UNKNOWN, claim, method="lexical",
                       reasons=["lexical: the evidence lacks words of the claim; no model to judge"])
    return Verdict(translate(status), claim, method="lexical")


def _modeled(claim: str, evidence: str, question: str, generate, mode: str) -> Verdict:
    """finding_grounding's modes (GROUNDING_VERDICT): vote (default) leads with
    her line-first verdict and takes the blind check's contradiction unless
    her verdict backs the claim; direct is hers alone; blind is blind alone.
    The scope guard sits on the direct path's contradiction."""
    reasons: List[str] = []
    d = None
    if mode in ("vote", "direct"):
        d, quote, changed = fg.direct_check(claim, claim, evidence, question, generate)
        if d == fg.CONFIRMED and not on_topic(claim, quote, changed):
            reasons.append(f"scope guard: the quoted line ({quote[:80]!r}) is not about the claim")
            d = None   # the blind check decides
        elif d == fg.CONFIRMED:
            reasons.append("direct: the quoted line says otherwise"
                           + (f" (changed: {', '.join(map(str, changed[:3]))})" if changed else ""))
            return Verdict(CONTRADICTED, claim, quote, list(changed), mode, reasons=reasons)
        elif d == fg.REJECTED:
            # The vote backs it whatever the blind check says: no need to ask.
            reasons.append("direct: a quoted line holds it")
            return Verdict(BACKED, claim, quote, list(changed), mode, reasons=reasons)
        elif mode == "direct":
            reasons.append("direct: no line of the evidence is about it")
            return Verdict(UNKNOWN, claim, method=mode, reasons=reasons)
    b = fg.confirm_blind(claim, claim, evidence, question, generate)
    method = "blind" if mode != "vote" else "vote"
    if b == fg.CONFIRMED:
        reasons.append("blind: the source's answer differs")
    elif b == fg.REJECTED:
        reasons.append("blind: the source gives the same answer")
    else:
        reasons.append("nothing in the evidence speaks to it")
    return Verdict(translate(b), claim, method=method, reasons=reasons)


def _against(claim: str, evidence: str, question: str, kind: str, generate) -> Verdict:
    """One verdict against one body of evidence, rule b first."""
    if not (evidence or "").strip():
        return Verdict(UNKNOWN, claim, method="none", reasons=["no evidence"])
    if not fg.has_lookup(evidence) and not (kind == "self" and fg.about_her(claim)):
        return Verdict(UNKNOWN, claim, method="none", evidence_source="world_state",
                       reasons=["lookup required: only the world-state block, and the claim isn't about her"])
    mode = os.environ.get("GROUNDING_VERDICT", "vote").lower()
    if generate is None or mode == "lexical":
        v = _lexical(claim, evidence, question)
    else:
        v = _modeled(claim, evidence, question, generate, mode if mode in ("vote", "direct", "blind") else "vote")
    v.evidence_source = "turn" if fg.has_lookup(evidence) else "world_state"
    return v


def judge(claim: str, *, question: str = "", evidence: Optional[str] = None, kind: str = "auto",
          lookup: str = "if_needed", generate: Optional[Callable] = None,
          look_up_fn: Optional[Callable] = None, model_pool=None) -> Verdict:
    """Backed, contradicted, unknown or not_checkable, for one claim.

    evidence: what the turn had (finding_grounding.turn_evidence's shape:
    lookups first, then "[world state]"). lookup: "never"; "if_needed" (the
    check_claims shape: if the turn's own lookups don't back it, look up what
    her selector would for the question, read-only, and judge again);
    "always". The lookup needs `look_up_fn` (finding_grounding.look_up's
    signature) or a `model_pool`; without either none runs."""
    claim = (claim or "").strip()
    if not claim:
        return Verdict(NOT_CHECKABLE, claim, method="none", reasons=["no claim"])
    if kind not in KINDS:
        kind = "auto"
    if kind in _CODE_KINDS:
        return Verdict(NOT_CHECKABLE, claim, method="code",
                       reasons=[f"kind {kind!r} is judged by its own code, not yet routed here"])
    if kind == "auto":
        kind = "self" if fg.about_her(claim) else "world"
    evidence = (evidence or "").strip()

    first = None
    if lookup != "always" and fg.has_lookup(evidence):
        first = _against(claim, evidence, question, kind, generate)
        if first.verdict == BACKED or lookup == "never":
            return first
    elif lookup == "never":
        return _against(claim, evidence, question, kind, generate)

    fn = look_up_fn or (fg.look_up if model_pool is not None else None)
    call, ev = "", ""
    if fn is not None:
        # What she should have looked up for the question: it is what the
        # reply has to agree with (2/7 vs 7/7 when asked from the claim alone).
        try:
            call, ev = fn(f'{question}\n(To check this statement: "{claim}")', model_pool)
        except Exception:
            logger.debug("Judge: look-up failed", exc_info=True)
            call, ev = "", ""
    if ev:
        # The lookup goes first so it is inside the WORLD_MARK split and the
        # page limit (check_claims appended it after the world block).
        v = _against(claim, f"[{call or 'lookup'}]\n{ev}\n\n{evidence}".strip(), question, kind, generate)
        v.evidence_source, v.evidence = call or "lookup", ev[:2000]
        return v
    if first is not None:
        return first
    v = _against(claim, evidence, question, kind, generate)
    if call and not ev:
        v.reasons.append(f"{call} returned nothing")
    return v


# ── Rule c: split before judging ────────────────────────────────────────────

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"“(\[]?[A-Z0-9])")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_SOCIAL = re.compile(r"^\s*(?:hi|hello|hey|thanks|thank you|sure|of course|happy to|let me know|"
                     r"i hope|feel free|good (?:morning|evening|night))\b", re.I)


def split_sentences(text: str) -> list:
    """Sentences (and list items) of a reply, in order."""
    out = []
    for line in (text or "").splitlines():
        line = _BULLET.sub("", line).strip()
        if not line:
            continue
        for s in _SENTENCE_END.split(line):
            s = s.strip()
            if s:
                out.append(s)
    return out


def _checkable(sentence: str) -> bool:
    return (len(fg._stems(sentence)) >= 2 and not sentence.rstrip().endswith("?")
            and not _SOCIAL.match(sentence))


def split_claims(reply: str, generate=None, question: str = "", scope: str = "all",
                 max_claims: int = MAX_CLAIMS) -> list:
    """The reply's claims, one statement each. A model extracts them when
    there is one; a quote it returns with several sentences is split; with no
    model (or a failed call), the reply's own sentences — for scope "self"
    only those about her."""
    claims = None
    if generate is not None:
        claims = fg.extract_claims(reply, generate, question, scope="self" if scope == "self" else "all")
    if claims is None:
        claims = [s for s in split_sentences(reply) if _checkable(s)]
        if scope == "self":
            claims = [s for s in claims if fg.about_her(s)]
    out = []
    for c in claims:
        for s in split_sentences(c) or [c]:
            if _checkable(s) and s not in out:
                out.append(s)
    return out[:max_claims]


def judge_reply(question: str, reply: str, evidence: Optional[str] = None, *, scope: str = "all",
                max_claims: int = MAX_CLAIMS, generate: Optional[Callable] = None,
                lookup: str = "if_needed", look_up_fn: Optional[Callable] = None, model_pool=None,
                stop_on_contradicted: bool = False) -> list:
    """A verdict for each claim in the reply (scope "self": her statements
    about herself; "all": every statement of fact), never one for the whole."""
    if not (reply or "").strip():
        return []
    fg._QUESTIONS_MEMO.clear()   # the blind check's step 1, reused within this reply only
    kind = "self" if scope == "self" else "auto"
    out = []
    for claim in split_claims(reply, generate, question, scope, max_claims):
        v = judge(claim, question=question, evidence=evidence, kind=kind, lookup=lookup,
                  generate=generate, look_up_fn=look_up_fn, model_pool=model_pool)
        out.append(v)
        if stop_on_contradicted and v.verdict == CONTRADICTED:
            break
    if out:
        logger.info("Judge: %s", "; ".join(f"{v.verdict}: {v.claim[:60]!r}"
                                           + (f" via {v.evidence_source}" if v.evidence_source else "")
                                           for v in out))
    return out
