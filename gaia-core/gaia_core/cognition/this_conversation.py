"""A question about something said earlier in this conversation (jqjb, 4xw7).

A session keeps its last few messages on screen; every finished exchange is
also written to the conversation record (ConversationMemory) the moment she
replies, so what the trim cut is already searchable. What failed was
reaching it: a made-up story's locker code and chief's name were told, the
session hit its message limit and was trimmed, and "what was the locker code
again?" was classed chat. Only phrasings like "what did we talk about…"
counted as a recall of the conversation, so nothing searched the record and
she said she didn't have it (four misses, one hit, 2026-12-23). She also
reached for read_file on her own working-set file, and her selector sent
palace(recall, topic="locker code") to the lookup memory, which held a sports
page about a locker room; she answered from that.

Code decides, before any model sees the turn:

- `refers_back`: the question points back at this conversation. A strong
  reference ("our story", "earlier in this chat", "read back", "you told
  me") always does. A weak one ("again", "remember", "earlier") or a plain
  question does when this session's own record holds a statement of theirs
  sharing the question's words. Only the session the transport names is
  searched, never one a name in the message points at.
- `redirect`: a tool call that reads her own working-set file is answered
  from this conversation's record instead.
- `palace_result`: a palace recall about this conversation gets this
  conversation's record in place of stored web lookups.
- `unrelated_note`: a recall whose result doesn't speak to the question says
  so, ahead of the result, so it isn't answered from.

All of it is off unless THIS_CONVERSATION_RECALL=1 (one change at a time;
scripts/recall_replay.py measures it).
"""
import logging
import os
import re
from typing import Any, Dict, List, Optional

from gaia_common.utils.lookup_memory import content_terms

logger = logging.getLogger("GAIA.ThisConversation")

FLAG = "THIS_CONVERSATION_RECALL"

# Points at this conversation whatever else it says.
_STRONG_RE = re.compile(
    r"\b(?:our|this|that)\s+(?:little\s+|made[- ]up\s+)?"
    r"(?:story|tale|game|role-?play|adventure|scenario|plot|campaign|conversation|chat|thread)\b"
    r"|\bthe\s+(?:story|tale|game|role-?play|scenario|plot)\s+(?:we|you|i)\b"
    r"|\b(?:earlier|before|previously|above)\s+in\s+(?:this|our|the)\s+(?:conversation|chat|thread|story)\b"
    r"|\b(?:read|scroll|look|go)\s+(?:it\s+|that\s+)?back\b"
    r"|\bread\s+(?:me\s+)?back\b"
    r"|\b(?:i|we)\s+(?:just\s+|already\s+)?(?:told|gave|showed)\s+you\b"
    r"|\byou\s+(?:just\s+|already\s+)?(?:told|gave|showed)\s+me\b"
    r"|\b(?:i|we)\s+(?:just\s+)?(?:said|mentioned|made\s+up|came\s+up\s+with)\b"
    r"|\bwe\s+(?:were\s+)?(?:making|made)\s+up\b",
    re.I)
# Points back only if the record holds it: "what was the code again?"
_ASKED_RE = re.compile(
    r"\?\s*$|^\s*(?:what|who|whom|whose|which|where|when|why|how|do|did|does|is|was|were|can|could|"
    r"remind|tell|read|recall|remember|say|repeat|give)\b", re.I)
# The reference itself, removed to leave what is asked about.
_REFERENCE_WORDS = frozenset("""
story stories tale game roleplay role-play adventure scenario plot campaign conversation chat thread
earlier before previously above again ago while bit moment minute remember recall remind read back scroll
look told tell gave give showed show said say mentioned made make making came come up just already
little made-up repeat what was were is are the our this that in of from about
""".split())
# Her own working-set file (conversation CFR); the record answers what it held.
_WORKING_SET_RE = re.compile(r"gaia_state/cfr\b|(?:^|/)cfr/[^/\s]*\.json\b", re.I)
_READ_TOOLS = {("file", "read"), ("read_file", ""), ("file", "")}
_RECALL_TOOLS = {("palace", "recall"), ("palace", "search"), ("memory", "recall"),
                 ("memory", "search"), ("palace", "")}
UNRELATED_NOTE = ("Nothing it returned is about what they asked{shared}. Tell them you found nothing "
                  "about it; don't answer from what it holds about something else.")
RECORD_NOTE = ("From this conversation's record: what was said here earlier, word for word, including "
               "what scrolled out of view. A record of what was said, not proof it is true.")


def enabled() -> bool:
    return os.getenv(FLAG, "0").strip().lower() not in ("0", "false", "no", "off", "")


def topic(text: str) -> str:
    """What is asked about, with the pointing-back words removed:
    "what was the locker code in our story again?" → "locker code"."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text or "")
    kept = [w for w in words if w.lower() not in _REFERENCE_WORDS
            and re.sub(r"'s$", "", w.lower()) not in _REFERENCE_WORDS]
    return " ".join(w for w in kept if content_terms(w))


def _user_statements(records: List[Dict[str, Any]]) -> List[str]:
    out = []
    for rec in records:
        text = str(rec.get("user") or rec.get("content") or "").strip()
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        # A question doesn't hold the answer; a message that asks and tells does.
        if text and not all(s.rstrip().endswith("?") for s in sentences):
            out.append(text)
    return out


def _record(session_id: str) -> List[Dict[str, Any]]:
    try:
        from gaia_common.utils.conversation_memory import ConversationMemory
        memory = ConversationMemory()
        return list(memory._read(memory._path(session_id)))
    except Exception:
        logger.debug("conversation record unreadable", exc_info=True)
        return []


def topic_window_enabled() -> bool:
    """CHAT_TOPIC_WINDOW=1: a plain question takes this chat's record only
    while its topic is still live here (w3ee). Off by default until measured."""
    return os.getenv("CHAT_TOPIC_WINDOW", "0").strip().lower() in ("1", "true", "yes", "on")


def _timeline(session_id: str, history=None) -> List[tuple]:
    """(user, reply, ts) for every exchange of the session: the record, plus
    any on screen not yet in it, oldest first."""
    from gaia_common.utils.conversation_memory import exchanges
    rows = [(r.get("user") or "", r.get("reply") or "", r.get("ts") or "") for r in _record(session_id)]
    seen = {u.strip().lower() for u, _, _ in rows}
    for user, reply, ts in exchanges([h for h in history or [] if isinstance(h, dict)]):
        if user.strip().lower() not in seen:
            rows.append((user, reply, ts or ""))
    return sorted(rows, key=lambda r: r[2] or "~")   # undated ones last


def live_topics(session_id: str, history=None, now=None) -> set:
    """The words still live in this conversation (w3ee): each word anyone used
    here, kept while its last mention is recent enough by the working set's
    own decay (conversation_cfr: CFR_RECENCY_HALFLIFE_TURNS exchanges, and past
    CFR_STALE_AFTER_HOURS, CFR_STALE_HALFLIFE_HOURS). A word drops once that
    weight falls under CHAT_TOPIC_FLOOR (0.25: two half-lives): the chat moved
    on, or enough time passed. Derived from the record; nothing new is stored."""
    from datetime import datetime, timezone
    from gaia_core.memory.conversation_cfr import _cfg_float, _parse_turn_timestamp
    halflife = _cfg_float("CFR_RECENCY_HALFLIFE_TURNS", 12.0)
    stale_after = _cfg_float("CFR_STALE_AFTER_HOURS", 2.0)
    stale_halflife = _cfg_float("CFR_STALE_HALFLIFE_HOURS", 3.0)
    floor = _cfg_float("CHAT_TOPIC_FLOOR", 0.25)
    now = now or datetime.now(timezone.utc)
    rows = _timeline(session_id, history)
    last: Dict[str, tuple] = {}
    for i, (user, reply, ts) in enumerate(rows):
        for stem in _stems(content_terms(f"{user} {reply}")):
            last[stem] = (i, ts)
    live = set()
    for stem, (i, ts) in last.items():
        weight = 0.5 ** ((len(rows) - 1 - i) / halflife) if halflife > 0 else 1.0
        when = _parse_turn_timestamp(ts) if ts else None
        if when is not None:
            hours = (now - when).total_seconds() / 3600.0
            if hours > stale_after and stale_halflife > 0:
                weight *= 0.5 ** ((hours - stale_after) / stale_halflife)
        if weight >= floor:
            live.add(stem)
    return live


def told_here(session_id: str, question: str, history=None, live: Optional[set] = None) -> bool:
    """Whether they said something in this session (on record or still on
    screen) that shares the question's words: all of them for a one- or
    two-word topic, two otherwise. With `live` (live_topics), the words shared
    with what they said must include one still live in the conversation: the
    topic is live, though not every word of the question need be."""
    want = _stems(content_terms(topic(question)))
    if not want:
        return False
    need = min(2, len(want))
    if live is not None and not (want & live):
        return False
    visible = [h for h in history or [] if isinstance(h, dict) and h.get("role") == "user"]
    asked = (question or "").strip().lower()
    statements = [t for t in _user_statements(_record(session_id) + visible) if t.strip().lower() != asked]
    for text in statements:
        shared = want & _stems(content_terms(text))
        if len(shared) >= need and (live is None or shared & live):
            return True
    # A name they made up here ("a village called Brindlewick") is theirs.
    try:
        from gaia_core.cognition.nlu.intent_detection import mentions_own_name, names_introduced
        names = [n for text in statements for n in names_introduced(text)]
        if live is not None:
            names = [n for n in names if _stems(content_terms(n)) & live]
        return mentions_own_name(question, names)
    except Exception:
        return False


# j80s: a story they started making up in this conversation. What's told in
# it is the story's, not the world's: the record keeps it.
_STORY_RE = re.compile(
    r"\blet'?s\s+(?:make\s+up|write|tell|invent|imagine|build|play\s+out)\s+(?:a|an|another|our|the)\s+"
    r"(?:\w+\s+){0,2}(?:story|tale|fable|adventure|myth|legend|world|scene)\b"
    r"|\b(?:make|making)\s+up\s+(?:a|an)\s+(?:\w+\s+){0,2}(?:story|tale)\b"
    r"|\blet'?s\s+(?:pretend|imagine|role-?play)\b|\bonce\s+upon\s+a\s+time\b"
    r"|\b(?:in|for)\s+(?:our|this|the)\s+(?:made-up\s+)?story\b", re.I)
_STORY_END_RE = re.compile(
    r"\b(?:out\s+of\s+character|ooc|(?:end|stop|done\s+with)\s+(?:the|our|this)\s+story|"
    r"back\s+to\s+(?:reality|real\s+life)|for\s+real\s+now|enough\s+of\s+the\s+story)\b", re.I)


def in_a_story(text: str, history=None, window: int = 12) -> bool:
    """Whether this message is part of a story they started making up here:
    it, or one of their last `window` messages, starts one, and none since
    has ended it ("out of character", "back to reality")."""
    said = [str(h.get("content") or "") for h in history or []
            if isinstance(h, dict) and h.get("role") == "user"][-window:]
    if not said or said[-1].strip() != (text or "").strip():
        said.append(text or "")
    for msg in reversed(said):
        if _STORY_END_RE.search(msg):
            return False
        if _STORY_RE.search(msg):
            return True
    return False


def told_exchanges(session_id: str, question: str, history=None, top_k: int = 3,
                   scan: int = 60) -> List[Dict[str, Any]]:
    """The exchanges that share the question's words by told_here's measure
    (all of a one- or two-word topic, two otherwise), oldest first: for a
    told-here question the record search missed (sj4e)."""
    want = _stems(content_terms(topic(question)))
    if not want:
        return []
    need = min(2, len(want))
    asked = (question or "").strip().lower()
    latest, _ = exchanges_source(session_id, history)
    out: List[Dict[str, Any]] = []
    for h in latest(scan):                       # newest first
        if (h.get("user") or "").strip().lower() == asked:
            continue
        if len(want & _stems(content_terms(f"{h.get('user', '')} {h.get('reply', '')}"))) >= need:
            out.append(h)
            if len(out) >= top_k:
                break
    return list(reversed(out))


def _stems(terms) -> set:
    """"works" and "work", "codes" and "code" are the same word here."""
    out = set()
    for t in terms or ():
        t = re.sub(r"'s$", "", str(t).lower())
        out.add(t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t)
    return out


# Words that point back at something said before, short of naming the chat
# ("what was the code again?", "do you remember…", "what did I say…").
# Words that point back at this conversation. One pattern (2026-12-24: a
# second copy had replaced the first, and "a moment ago" stopped counting).
_WEAK_RE = re.compile(
    r"\b(?:again|remember|recall|remind|earlier|before|previously|mentioned|"
    r"a\s+(?:while|bit|moment|minute|second)\s+ago|just\s+now|"
    r"(?:i|we|you)\s+(?:said|say|told|tell|called|named|picked|chose|decided|asked|ask))\b"
    r"|\bdid\s+(?:i|we|you)\s+(?:say|tell|call|name|pick|choose|decide|mention|ask)\b",
    re.I)


def weak_reference(text: str) -> bool:
    return bool(_WEAK_RE.search(text or ""))


# 8pgd: "Why did you pick that name?" points at something on screen: the noun
# after a demonstrative. Words that follow one without naming a thing don't.
_POINTED_RE = re.compile(r"\b(?:that|this|those|these)\s+([a-z]{3,})\b", re.I)
_NOT_POINTED = {"time", "way", "one", "ones", "day", "week", "month", "year", "morning", "evening", "night",
                "is", "was", "are", "were", "has", "had", "does", "did", "will", "would", "could", "should",
                "much", "many", "kind", "sort", "thing", "things", "stuff", "point", "case", "part", "you", "she"}


def pointed_nouns(text: str) -> List[str]:
    """The nouns after "that / this / those / these" in `text`."""
    return [m.group(1).lower() for m in _POINTED_RE.finditer(text or "")
            if m.group(1).lower() not in _NOT_POINTED]


def points_at_recent(text: str, history=None, window: int = 6) -> bool:
    """A pointed-at noun is in the last `window` messages, theirs or hers."""
    nouns = _stems(pointed_nouns(text))
    if not nouns:
        return False
    recent = " ".join(str(m.get("content") or "") for m in (history or [])[-window:] if isinstance(m, dict))
    return bool(nouns & _stems(re.findall(r"[a-z]+", recent.lower())))


def pointed_exchanges(session_id: str, question: str, history=None, top_k: int = 3,
                      scan: int = 6) -> List[Dict[str, Any]]:
    """The latest exchanges holding a noun the question points at ("that
    name"), oldest first. Matched as words: the record search drops common
    words like "name", and "that name" means the turn that gave one (8pgd)."""
    nouns = _stems(pointed_nouns(question))
    if not nouns:
        return []
    asked = (question or "").strip().lower()
    latest, _ = exchanges_source(session_id, history)
    out = [h for h in latest(scan)
           if (h.get("user") or "").strip().lower() != asked
           and nouns & _stems(re.findall(r"[a-z]+", f"{h.get('user', '')} {h.get('reply', '')}".lower()))]
    return list(reversed(out[:top_k]))


# "What were the two questions I asked you?", "what did I just say?",
# "my last message": about what they said, not about a topic in it.
_ASKS_WHAT_SAID_RE = re.compile(
    r"\bwhat\b[\w\s',]{0,40}?\b(?:i|we)\s+(?:just\s+)?(?:asked|said|told|wrote|typed|sent)\b"
    r"|\bwhat\s+did\s+(?:i|we)\s+(?:just\s+)?(?:ask|say|tell|write|type|send)\b"
    r"|\bmy\s+(?:last|previous|earlier|first)\s+(?:\w+\s+)?(?:questions?|messages?)\b", re.I)
_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "both": 2}


def asks_what_was_said(text: str) -> bool:
    return bool(_ASKS_WHAT_SAID_RE.search(text or ""))


# Words about the asking itself, not a topic: what's left of a question's
# topic without them is what it's about.
_META_WORDS = {"question", "questions", "ask", "asked", "asking", "say", "said", "tell", "told",
               "write", "wrote", "type", "typed", "send", "sent", "message", "messages", "last",
               "first", "previous", "earlier", "moment", "ago", "just", "thing", "things", "talk"}


def asks_for_latest(text: str) -> bool:
    """"What were the two questions I asked you?": what they said last, with
    no topic to search for. "What did I say the locker code was?" names one
    (the locker code), so it's searched (w3ee replay: it read the last three
    exchanges instead)."""
    if not asks_what_was_said(text):
        return False
    rest = [w for w in re.findall(r"[a-z0-9'-]+", topic(text).lower())
            if w not in _META_WORDS and w not in _COUNT_WORDS and not w.isdigit()]
    return not rest


def _how_many(text: str, default: int = 3) -> int:
    for w in re.findall(r"[a-z]+|\d+", (text or "").lower()):
        if w.isdigit():
            return max(1, min(int(w), 8))
        if w in _COUNT_WORDS:
            return _COUNT_WORDS[w]
    return default


def strong_reference(text: str) -> bool:
    return bool(_STRONG_RE.search(text or ""))


def refers_back(text: str, session_id: str, history=None) -> bool:
    """A question about something said earlier in this conversation."""
    stripped = (text or "").strip()
    if not stripped or len(stripped) > 300 or not _ASKED_RE.search(stripped):
        return False
    low = stripped.lower()
    if "http://" in low or "https://" in low:
        return False
    if strong_reference(stripped) or asks_what_was_said(stripped):
        return True
    try:
        from gaia_core.cognition.nlu.intent_detection import asks_to_look_up, is_current_question
        if asks_to_look_up(stripped) or is_current_question(stripped):
            return False  # "look up …", "what's the weather now?": the world, not the record
    except Exception:
        pass
    # Weak: only when they told it here. A plain question with no pointing
    # back ("Where is the Eiffel Tower?" after they mentioned a trip there) is
    # not about the chat: it keeps its usual path; told_plain() adds the record.
    return weak_reference(stripped) and (told_here(session_id, stripped, history)
                                         or points_at_recent(stripped, history))


def told_plain(text: str, session_id: str, history=None) -> bool:
    """A plain question on something they told here, with no pointing back:
    "Where does Talia work?" in a story they made up. The record is added to
    its usual grounding, not put in its place (the world may answer it too)."""
    stripped = (text or "").strip()
    if not stripped or len(stripped) > 300 or not _ASKED_RE.search(stripped):
        return False
    if strong_reference(stripped) or weak_reference(stripped):
        return False   # refers_back() decides those
    low = stripped.lower()
    if "http://" in low or "https://" in low:
        return False
    try:
        from gaia_core.cognition.nlu.intent_detection import asks_to_look_up, is_current_question
        if asks_to_look_up(stripped) or is_current_question(stripped):
            return False
    except Exception:
        pass
    if topic_window_enabled():
        return told_here(session_id, stripped, history, live=live_topics(session_id, history))
    return told_here(session_id, stripped, history)


def said_earlier(session_id: str, text: str, history=None, limit: int = 800) -> str:
    """What they told her earlier in this conversation that shares a word with
    `text` (newest first), from the record or, without one, the turns on
    screen. Questions are left out: they don't hold an answer. yj81.1: the
    second mind saw only the last six messages, and doubted a key they'd
    given her sixteen messages back."""
    want = content_terms(text or "")
    if not want:
        return ""
    from gaia_common.utils.conversation_memory import recorded
    visible = [h for h in history or [] if isinstance(h, dict) and h.get("role") == "user"]
    records = _record(session_id) if recorded(session_id) else []
    out, seen, size = [], set(), 0
    for said in reversed(_user_statements(records + visible)):
        key = said.strip().lower()
        if key in seen or not (want & content_terms(said)):
            continue
        seen.add(key)
        if size + len(said) > limit:
            break
        out.append(said)
        size += len(said)
    return "\n".join(out)


def _visible_exchanges(history) -> List[Dict[str, Any]]:
    """The exchanges still in the session's history, oldest first, shaped like
    the record's: each user message with the reply that followed it."""
    out: List[Dict[str, Any]] = []
    pending = None
    for h in history or []:
        if not isinstance(h, dict):
            continue
        role, text = h.get("role"), str(h.get("content") or "").strip()
        if role == "user" and text:
            pending = {"user": text, "reply": "", "ts": h.get("timestamp") or ""}
        elif role == "assistant" and pending is not None and text:
            pending["reply"] = text
            out.append(pending)
            pending = None
    return out


def _search_visible(exchanges: List[Dict[str, Any]], t: str, top_k: int) -> List[Dict[str, Any]]:
    """ConversationMemory.recall's scoring, over the visible exchanges."""
    from gaia_common.utils.conversation_memory import MIN_SCORE
    want = content_terms(t)
    if not want:
        return []
    scored = []
    for i, rec in enumerate(exchanges):
        have = content_terms(f"{rec.get('user', '')} {rec.get('reply', '')}")
        score = len(want & have) / len(want)
        if score >= MIN_SCORE:
            scored.append((score, i, rec))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    return [rec for _, _, rec in scored[:top_k]]


def exchanges_source(session_id: str, history=None):
    """Where this session's exchanges come from: (latest(n), search(topic, top_k)).

    latest is newest first, like ConversationMemory.latest; search scores like
    ConversationMemory.recall. A recorded session reads its record. yj81.1: a
    session with no record (a drill, a service caller) is read from the turns
    still on screen, since an empty record isn't "nothing was said".
    """
    from gaia_common.utils.conversation_memory import ConversationMemory, recorded
    if recorded(session_id):
        memory = ConversationMemory()
        return (lambda n: memory.latest(session_id, n),
                lambda t, k: memory.recall(session_id, t, top_k=k))
    shown = _visible_exchanges(history)
    return (lambda n: list(reversed(shown))[:n],
            lambda t, k: _search_visible(shown, t, k))


def _rows(session_id: str, question: str, top_k: int = 3, history=None) -> List[Dict[str, Any]]:
    from gaia_common.utils.conversation_memory import local_day
    t = topic(question)
    latest, search = exchanges_source(session_id, history)
    if asks_for_latest(question):
        # What they said last, in order: no topic to search for.
        hits = list(reversed(latest(_how_many(question))))   # oldest first
    else:
        hits = search(t, top_k) if t else []
    if not hits and (not t or strong_reference(question)):
        hits = latest(top_k)
    return [{"title": "earlier in this conversation",
             "snippet": (f"On {local_day(h.get('ts') or '')}, they said: \"{h.get('user', '')}\""
                         f" and you replied: \"{(h.get('reply') or '')[:300]}\"")}
            for h in hits]


def record_result(session_id: str, question: str, top_k: int = 3, history=None) -> Dict[str, Any]:
    """This conversation's record for `question`, in a palace recall's shape.
    A session with no record is read from `history` (the turns on screen)."""
    rows = _rows(session_id, question, top_k, history)
    t = topic(question)
    if rows:
        return {"ok": True, "query": t or question, "source": "this conversation", "note": RECORD_NOTE,
                "lookups": [], "results": rows, "result_count": len(rows)}
    return {"ok": True, "query": t or question, "source": "this conversation", "found": False,
            "lookups": [], "results": [], "result_count": 0,
            "note": f"Nothing about {t or 'that'} was said earlier in this conversation."}


def _key(tool_name: str, action: Optional[str]):
    name = (tool_name or "").strip().lower()
    act = (action or "").strip().lower()
    if "(" in name:
        name, _, rest = name.partition("(")
        act = act or rest.rstrip(")")
    return name, act


def reads_working_set(tool_name: str, action: Optional[str], params: Optional[dict]) -> bool:
    name, act = _key(tool_name, action or (params or {}).get("action"))
    if (name, act) not in _READ_TOOLS and name not in ("read_file",):
        return False
    path = str((params or {}).get("path") or (params or {}).get("file") or "")
    return bool(_WORKING_SET_RE.search(path))


def redirect(tool_name: str, action: Optional[str], params: Optional[dict],
             session_id: str, question: str) -> Optional[Dict[str, Any]]:
    """A read of her own working-set file, answered from this conversation's
    record (what it held, and what scrolled out of it). None otherwise."""
    if not enabled() or not reads_working_set(tool_name, action, params):
        return None
    logger.info("ThisConversation: %s on her working set; answered from this conversation's record", tool_name)
    return record_result(session_id, question)


def palace_result(tool_name: str, action: Optional[str], params: Optional[dict], output: Any,
                  session_id: str, question: str, history=None) -> Any:
    """A palace recall about this conversation: this conversation's record in
    place of the stored web lookups. Any other result is returned as it was."""
    if not enabled() or not isinstance(output, dict):
        return output
    name, act = _key(tool_name, action or (params or {}).get("action"))
    if (name, act) not in _RECALL_TOOLS:
        return output
    asked_topic = str((params or {}).get("topic") or (params or {}).get("query") or "")
    about_here = (strong_reference(asked_topic) or strong_reference(question)
                  or refers_back(question, session_id, history)
                  or (asked_topic and told_here(session_id, asked_topic, history)))
    if not about_here:
        return output
    rec = record_result(session_id, f"{asked_topic} {question}".strip() if asked_topic else question, history=history)
    if not rec.get("results"):
        rec = record_result(session_id, asked_topic or question, history=history)
    dropped = len(output.get("lookups") or [])
    logger.info("ThisConversation: palace recall about this conversation; record (%d) replaces %d lookup(s)",
                len(rec.get("results") or []), dropped)
    return rec


def unrelated_note(question: str, result_text: str) -> str:
    """A note for a recall whose result doesn't answer the question, or "".
    Sharing one word isn't enough: "locker code" against a page about a
    locker room shares "locker" only."""
    if not enabled():
        return ""
    want = content_terms(topic(question))
    if not want or not (result_text or "").strip() or result_text.startswith("(no result"):
        return ""
    have = content_terms(result_text)
    shared = want & have
    if len(shared) >= min(2, len(want)):
        return ""
    return UNRELATED_NOTE.format(
        shared=f" (it shares only the word {', '.join(sorted(shared))})" if shared else "")
