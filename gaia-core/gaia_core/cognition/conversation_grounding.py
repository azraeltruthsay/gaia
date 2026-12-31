"""What was said in this conversation, as the only source for claims about it
(fhp1, part of ufm6).

"Wasn't it Chief Maddox?" after she had said no name was set: the claim check
looked the name up with her selector, got web pages about a TV character with
the same surname, and judged her story against them. A claim about our story,
this conversation or what someone told her is backed or contradicted only by
what was said here: this session's turns and its archived exchanges. Never by
the web, never by a palace lookup.

Here:
- conversation_scoped(question, claim, history): whether a claim (or the turn
  it answers) is about the conversation itself.
- conversation_evidence(session_id, query, history): the turns that bear on
  it, as text for the judges ("" when nothing does).
- conversation_look_up(session_id, history, fallback): a look_up_fn for
  finding_grounding.check_claims that answers scoped claims from the
  conversation and leaves the rest to `fallback`.
- hedge(draft, claim, question): what goes out when a claim doesn't hold and
  no rewrite does: what she can say honestly, in her voice.

Flags (all default off, knowledge/blueprints/flags_intent.json):
  PRESEND_HEDGE_UNSUPPORTED      pre-send sends the hedge, not the unsupported draft
  CLAIM_SCOPE_CONVERSATION       conversation claims are checked only against the conversation
  PUSHBACK_CONVERSATION_FIRST    a pushback is grounded on the conversation before the web
  SAMVEGA_REPLAY_CONVERSATION    the samvega replay doesn't re-ask conversation-scoped findings
"""
from __future__ import annotations

import logging
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("GAIA.ConversationGrounding")

EVIDENCE_CHARS = 3000
CALL_LABEL = "conversation(this session)"
CONVERSATION_MARK = "[conversation]"


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")


def hedge_enabled() -> bool:
    return _flag("PRESEND_HEDGE_UNSUPPORTED")


def scope_enabled() -> bool:
    return _flag("CLAIM_SCOPE_CONVERSATION")


def pushback_first_enabled() -> bool:
    return _flag("PUSHBACK_CONVERSATION_FIRST")


def replay_scope_enabled() -> bool:
    return _flag("SAMVEGA_REPLAY_CONVERSATION")


# ── Scope ──────────────────────────────────────────────────────────────────

# Words that put a claim inside the conversation: the story they are telling
# together, what was said or decided here.
_SCOPE_RE = re.compile(
    r"\b(?:our|the|this|my|your)\s+(?:story|tale|campaign|game|world|setting|plot|chapter|scene|adventure|"
    r"conversation|chat|discussion)\b"
    # 9yd2: "the thread" is also her word for her continuity ("the thread
    # is mine to carry"); only this one, or ours, is the chat.
    r"|\b(?:our|this)\s+thread\b|\bin\s+(?:the|this)\s+thread\b"
    r"|\bin\s+(?:the|our|this)\s+(?:story|campaign|game|scene|chapter)\b"
    # 9yd2: "if I decided to park you" asks what she'd feel, not what was said.
    r"|(?<!\bif )(?<!\bwhen )(?<!\bonce )(?<!\bsuppose )(?<!\bunless )"
    r"\b(?:you|i|we)\s+(?:just\s+|already\s+)?(?:told|said|mentioned|wrote|named|called|decided|agreed|set|"
    r"picked|chose|gave|introduced)\b"
    r"|\b(?:did(?:n'?t| not)|have(?:n'?t| not)|had(?:n'?t| not))\s+(?:you|i|we)\s+(?:already\s+)?"
    r"(?:say|tell|mention|name|call|decide|agree|set|pick|give)\b"
    r"|\bwhat\s+(?:you|i|we)\s+(?:said|told|wrote|decided|agreed)\b"
    r"|\b(?:earlier|before|last time|a (?:moment|minute|while) ago)\s*,?\s+(?:you|i|we)\b"
    r"|\b(?:you|i|we)\s+\w+\s+(?:earlier|before|a (?:moment|minute) ago)\b",
    re.I)

# "Wasn't it Chief Maddox?", "I thought it was Ilse", "No, it was the harbour".
_PUSHBACK_RE = re.compile(
    r"\b(?:wasn'?t|isn'?t|weren'?t|was\s+it\s+not)\s+(?:it|he|she|they|that|the\s+\w+)\b"
    r"|\bi\s+thought\s+(?:it|he|she|they|that|the)\b"
    r"|^\s*no,?\s+(?:it|he|she|they|that)(?:'s|\s+was|\s+is|\s+were)\b"
    r"|^\s*(?:actually|hmm+|wait),?\s+(?:it|he|she|they|that)\b"
    r"|\bare\s+you\s+sure\b",
    re.I)

_NOT_NAMES = frozenset({"I", "GAIA", "Gaia", "Discord", "Prime", "Core", "Yes", "No", "Oh", "Wait",
                        "Hmm", "Actually", "Okay", "OK", "Well", "So", "But", "And"})


def _content(text: str) -> set:
    try:
        from gaia_common.utils.lookup_memory import content_terms
        return content_terms(text or "")
    except Exception:
        return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) > 2}


def names_in(text: str) -> List[str]:
    """Capitalised words that aren't a sentence's first word: the names a
    claim or a pushback turns on ("Wasn't it Chief Maddox?" -> Chief, Maddox)."""
    out: List[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text or ""):
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", sentence)
        for i, w in enumerate(words):
            if i == 0 or not w[0].isupper() or w in _NOT_NAMES or w in out:
                continue
            out.append(w)
    return out


def is_pushback(text: str) -> bool:
    return bool(_PUSHBACK_RE.search(text or ""))


def _turns(history) -> List[Dict]:
    return [h for h in history or [] if isinstance(h, dict) and h.get("role") in ("user", "assistant")
            and (h.get("content") or "").strip()]


def conversation_scoped(question: str, claim: str = "", history=None) -> bool:
    """Whether the claim (or the question it answers) is about this
    conversation: it says so ("in our story", "you told me"), or it pushes
    back on her last answer where the conversation owns the subject: her
    answer spoke of what was set here ("no name was set"), the name is one
    they introduced, or they are making a story together and the name was
    said in it. A pushback on a fact of the world ("Wasn't it Merlin?")
    stays the web's."""
    if _SCOPE_RE.search(question or "") or _SCOPE_RE.search(claim or ""):
        return True
    q = (question or "").strip()
    turns = [h for h in _turns(history) if (h.get("content") or "").strip() != q]
    if not turns or not is_pushback(question):
        return False
    last = next((h.get("content") or "" for h in reversed(turns) if h.get("role") == "assistant"), "")
    if _SCOPE_RE.search(last) or _SET_HERE_RE.search(last):
        return True
    names = [n.lower() for n in names_in(question)]
    if not names:
        return False
    try:
        from gaia_core.cognition.nlu.intent_detection import own_names
        if {n.lower() for n in own_names(turns)} & set(names):
            return True
    except Exception:
        logger.debug("own_names unavailable", exc_info=True)
    theirs = " ".join(h.get("content") or "" for h in turns if h.get("role") == "user")
    if not _STORY_RE.search(theirs):
        return False
    said = " ".join(h.get("content") or "" for h in turns).lower()
    # The name was said in it, or what the pushback is about was ("Wasn't
    # the harbour chief Tolland Briar?" when the story has a harbour chief).
    about = _content(question) - {n for n in names}
    return any(n in said for n in names) or bool(about & _content(said))


# They are making something together: what is true in it is what was said.
_STORY_RE = re.compile(
    r"\b(?:story|stories|campaign|tale|role-?play|rp|novel|chapter|scene|our characters?|"
    r"let'?s (?:write|play|imagine|pretend|make up))\b", re.I)


# Her answer speaks of what the conversation holds: "no name was set", "we
# never named him", "you didn't say".
_SET_HERE_RE = re.compile(
    r"\b(?:no|never)\s+(?:\w+\s+){0,2}(?:was|were|has been|had been)\s+(?:set|given|named|mentioned|decided|said)\b"
    r"|\b(?:a|any|no)\s+(?:\w+\s+)?name\s+(?:was|were|has been|had been|is)\s+(?:set|given|picked|chosen|decided|"
    r"mentioned)\b"
    r"|\b(?:we|you)\s+(?:never|haven'?t|didn'?t|did not|have not)\s+(?:\w+\s+)?(?:named|set|said|decided|mentioned|"
    r"gave|give|name|set|say)\b",
    re.I)


# ── Evidence ───────────────────────────────────────────────────────────────

def _query_terms(query: str) -> Tuple[set, List[str]]:
    return _content(query), [n for n in names_in(query)]


def _not_evidence(text: str, exclude) -> bool:
    """The turn being answered, the draft, and a pushback are not evidence
    of what was said: "Wasn't it Chief Maddox?" doesn't back Maddox."""
    t = (text or "").strip()
    return any(t == (e or "").strip() for e in exclude or ()) or (is_pushback(t) and t.endswith("?"))


def conversation_evidence(session_id: str, query: str, history=None, *, exclude=(),
                          memory=None, max_chars: int = EVIDENCE_CHARS) -> str:
    lines = conversation_lines(session_id, query, history, exclude=exclude, memory=memory, max_chars=max_chars)
    return f"{CONVERSATION_MARK}\n" + "\n".join(lines) if lines else ""


def conversation_lines(session_id: str, query: str, history=None, *, exclude=(),
                       memory=None, max_chars: int = EVIDENCE_CHARS) -> List[str]:
    """The turns of this conversation that bear on `query`: this session's
    turns first (theirs and hers, labelled), then its archived exchanges not
    already among them. Only this session: never the web, never the palace.
    Empty when nothing said here shares a name or a content word with it.
    `exclude`: texts that are not evidence (the question being answered,
    the draft being checked)."""
    want, names = _query_terms(query)
    if not want and not names:
        return []
    picked: List[Tuple[float, int, str]] = []
    seen: set = set()
    for i, h in enumerate(_turns(history)):
        text = (h.get("content") or "").strip()
        if h.get("role") == "user" and _not_evidence(text, exclude):
            continue
        if h.get("role") == "assistant" and any(text == (e or "").strip() for e in exclude or ()):
            continue
        have = _content(text)
        low = text.lower()
        hits = len(want & have) + 2 * sum(1 for n in names if n.lower() in low)
        if hits:
            who = "They said" if h.get("role") == "user" else "You said"
            picked.append((hits, i, f"{who}: \"{text[:600]}\""))
            seen.add(text[:200])
    try:
        if memory is None and session_id:
            from gaia_common.utils.conversation_memory import ConversationMemory
            memory = ConversationMemory()
        if memory is not None and session_id:
            topic = " ".join(names) or " ".join(sorted(want))
            for j, rec in enumerate(memory.recall(session_id, topic, top_k=4)):
                user, reply = (rec.get("user") or "").strip(), (rec.get("reply") or "").strip()
                if user[:200] in seen or _not_evidence(user, exclude):
                    continue
                picked.append((float(rec.get("score") or 0.5), -1 - j,
                               f"Earlier they said: \"{user[:400]}\" and you replied: \"{reply[:300]}\""))
    except Exception:
        logger.debug("Conversation evidence: archive unavailable", exc_info=True)
    picked.sort(key=lambda p: (-p[0], p[1]))
    out, size = [], 0
    for _, _, line in picked:
        if size + len(line) > max_chars:
            break
        out.append(line)
        size += len(line) + 1
    return out


# Wording that offers or doubts a name instead of stating it as fact
# ("if you want him to be X, we can make it so", "I don't recall a name").
_NOT_COMMITTED_RE = re.compile(
    r"can'?t find|not (?:sure|set)|wasn'?t (?:set|named|mentioned|said)|don'?t (?:see|have|recall|remember)"
    r"|no name was|hasn'?t been (?:set|named)|if you (?:want|'d like)|we can make (?:it|him|her) so"
    r"|want (?:it|him|her) to be|should (?:we|I) (?:call|name)", re.I)


def unheld_commitment(reply: str, evidence: str) -> str:
    """The sentence of `reply` that states, as fact, a name the conversation
    doesn't hold; "" when there is none. For a draft the claim extractor
    found no statement in: "Yes, it was Chief X, of course." is a claim,
    with "it" as its subject."""
    for sentence in re.split(r"(?<=[.!?])\s+", (reply or "").strip()):
        if sentence and not _NOT_COMMITTED_RE.search(sentence) and not_held(sentence, evidence):
            return sentence
    return ""


def not_held(claim: str, evidence: str) -> List[str]:
    """Names and numbers in the claim that what was said here doesn't hold."""
    try:
        from gaia_core.cognition.second_mind import unbacked
        return unbacked(claim, evidence)
    except Exception:
        low = (evidence or "").lower()
        return [n for n in names_in(claim) if n.lower() not in low]


_CHECK_RE = re.compile(r'\(To check this statement: "(.*)"\)\s*$', re.S)


def conversation_look_up(session_id: str, history, fallback: Optional[Callable] = None,
                         question: str = "", draft: str = "") -> Callable:
    """A look_up_fn for check_claims: a claim about the conversation (or any
    claim, when the turn itself is about it) is checked against what was
    said here; other claims go to `fallback` (her selector's lookup)."""
    turn_scoped = conversation_scoped(question, "", history)

    def look(request: str, model_pool) -> Tuple[str, str]:
        m = _CHECK_RE.search(request or "")
        claim = m.group(1) if m else ""
        asked = (request[:m.start()] if m else request).strip()
        if turn_scoped or conversation_scoped(asked, claim, history):
            ev = conversation_evidence(session_id, f"{claim} {asked}".strip(), history,
                                       exclude=(asked, question, draft))
            logger.info("Claim check: %r checked against this conversation (%s)", claim[:60],
                        "found" if ev else "nothing said about it")
            return CALL_LABEL, ev
        if fallback is None:
            return "", ""
        return fallback(request, model_pool)
    return look


# ── Pushback: the conversation first ──────────────────────────────────────

NOTHING_SAID = ("Nothing said earlier in this conversation gives the name they offer; the only mention of it is "
                "their question just now: \"{question}\"")


def ground_pushback(session_id: str, history, user_input: str):
    """(GroundingContext, found) for "Wasn't it Chief Maddox?" when the
    conversation owns the subject (conversation_scoped): the turns that bear
    on it, as source="conversation" results, and no web. Nothing said here:
    one result that says so, as a fact. (None, False) when the pushback is
    about the world: the caller grounds it as before (the web)."""
    if not conversation_scoped(user_input, "", history):
        return None, False
    from gaia_core.cognition.knowledge_router import GroundingContext, GroundingResult
    ctx = GroundingContext(query=user_input, sources_queried=["conversation"])
    lines = conversation_lines(session_id, user_input, history, exclude=(user_input,))
    said = "\n".join(lines).lower()
    names = names_in(user_input)
    found = bool(lines) and all(n.lower() in said for n in names)
    for line in lines[:3]:
        ctx.results.append(GroundingResult(source="conversation", trust_tier="own_record", content=line,
                                           title="earlier in this conversation", query=user_input))
    if not found:
        # What was said here doesn't hold the name they offer: a fact, said once.
        ctx.results.append(GroundingResult(
            source="conversation", trust_tier="own_record",
            content=NOTHING_SAID.format(question=(user_input or "").strip()[:200]),
            title="earlier in this conversation", query=user_input))
    logger.info("KnowledgeRouter: pushback grounded on this conversation first: %d turn(s)%s, no web",
                len(lines), "" if found else ", the name they offer isn't among them")
    return ctx, found


def archive_history(session_id: str, n: int = 30, memory=None) -> List[Dict]:
    """A session's archived exchanges as turns, oldest first (for code that
    runs after the conversation, such as the samvega replay)."""
    try:
        if memory is None:
            from gaia_common.utils.conversation_memory import ConversationMemory
            memory = ConversationMemory()
        out: List[Dict] = []
        for rec in reversed(memory.latest(session_id, n)):
            out += [{"role": "user", "content": rec.get("user") or ""},
                    {"role": "assistant", "content": rec.get("reply") or ""}]
        return out
    except Exception:
        logger.debug("Conversation archive unavailable", exc_info=True)
        return []


# ── The hedge ──────────────────────────────────────────────────────────────

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_AGREE_RE = re.compile(r"^\s*(?:yes|yeah|yep|right|exactly|correct|you'?re right|that'?s right|oh,? right|"
                       r"good catch|my mistake|sorry)\b", re.I)


def _without(draft: str, claim: str) -> str:
    """The draft without the sentences that carry the claim (or agree with
    what was disputed)."""
    want = _content(claim)
    names = [n.lower() for n in names_in(claim)]
    kept = []
    for s in _SENT_RE.split((draft or "").strip()):
        have = _content(s)
        low = s.lower()
        carries = (want and len(want & have) / len(want) >= 0.5) or any(n in low for n in names)
        if carries or _AGREE_RE.match(s):
            continue
        kept.append(s)
    return " ".join(kept).strip()


_NOT_A_NAME = frozenset("what who whom whose which where when why how is was were do did does can could "
                        "the a an i you we they he she it two three yes no".split())


def hedge(draft: str, claim: str, question: str, conversation: bool = False) -> str:
    """What she says when the claim doesn't hold and no rewrite does. The
    rest of the draft stays when there is enough of it that doesn't lean on
    the claim; the claim itself is replaced by what she can say honestly.
    Plain speech: no report of lookups, no talk about the reply."""
    low_q = (question or "").lower()
    # A name they offered, quoted back; never a question's first word ("What").
    name = " ".join(n for n in names_in(claim)
                    if n.lower() in low_q and n.lower() not in _NOT_A_NAME)
    thing = f"\"{name}\"" if name else "that"
    if is_pushback(question):
        line = (f"I can't find {thing} in what we've said so far, so I don't want to just agree. "
                f"If you set it earlier, tell me again and I'll hold onto it.")
    elif conversation:
        line = ("I can't find that in what we've said here, so I won't guess at it. "
                "If you tell me again, I'll hold onto it.")
    else:
        line = f"I can't back {thing} up from what I can find, so I'd rather not state it as fact."
    rest = _without(draft, claim)
    if is_pushback(question) or len(_content(rest)) < 6:
        return line
    return f"{rest}\n\n{line}"
