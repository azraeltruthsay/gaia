"""What the person wants, read by meaning (d3px).

Keywords sent "how many containers run your architecture?" to a four-phase
planning pipeline and every general-knowledge question to small talk. On 166
real messages (2026-11-06): today's rules 47%; Core on the CPU, asked to
label a message, answered it instead (25%); the embedding model's nearest
labeled examples 63%; a rule when one fires (33/35 right), the embedding
otherwise, 73%.

On every turn the combined reading is written beside what routing did
(shadow log), off the turn's thread; a failure costs nothing.

It routes one thing: whether a turn searches the web (web_not_needed).
On 847 labeled real messages (2026-11-27; group chat included, so the
12-way reading is 57%), with a rule's reading or an embedding reading at
similarity >= 0.6 (chat 0.45): of the turns where the web had run, it
would have stopped 23 of 46 searches made for chat, her self, her state,
a told fact, something to compose, a recall or a tool, and 1 of 29 made
for a question about the world ("can you explain haikus to me?"). Her own
memory and documents are still searched either way.

The labeled examples are private conversations and live outside git, in
/shared/evals/intent_d3px/labeled.json. Without them, nothing is logged.
"""
import collections
import json
import logging
import os
import re
import threading
import time
from typing import List, Optional

logger = logging.getLogger("GAIA.IntentShadow")

EXAMPLES_PATH = os.environ.get("INTENT_SHADOW_EXAMPLES", "/shared/evals/intent_d3px/labeled.json")
LOG_PATH = os.environ.get("INTENT_SHADOW_LOG", "/shared/evals/intent_d3px/shadow.jsonl")
_MAX_LOG_BYTES = 5 * 1024 * 1024
_K = 3

_KEYWORD_LABELS = {"recitation": "recite", "read_file": "tool", "write_file": "tool", "find_file": "tool",
                   "list_files": "tool", "list_tree": "tool", "list_tools": "tool", "shell": "tool",
                   "correction": "dispute"}
_SKIP_SOURCES = {"heartbeat", "initiative", "sleep", "system"}

# Readings that never need the web, and how close the nearest labeled
# example must be for the embedding's reading to count (a rule's always does).
# Chat lower: short social lines sit far from every example ("Haha, you
# nailed that one" 0.47) and chat readings stay precise there (847 labels:
# above 0.45, 4 of ~115 needed the web, each a request to explain settled
# science; below 0.4 came "What's a good way to cook rice?").
NO_WEB = frozenset({"chat", "self", "state", "tell", "create", "recall", "tool"})
WEB_FLOOR = float(os.environ.get("INTENT_WEB_FLOOR", "0.6"))
WEB_FLOOR_BY_LABEL = {"chat": float(os.environ.get("INTENT_WEB_FLOOR_CHAT", "0.45"))}

_lock = threading.Lock()
_examples: Optional[list] = None
_matrix = None


def enabled() -> bool:
    return os.environ.get("INTENT_SHADOW", "1").lower() in ("1", "true", "yes", "on")


def by_rules(text: str, history: list) -> Optional[str]:
    """The label a precise rule gives, or None when none fires."""
    from gaia_core.cognition.nlu.intent_detection import (
        _keyword_intent_classify, is_conversation_followup, is_conversation_recall,
        is_factual_pushback, is_knowledge_followup)
    from gaia_core.cognition.told_facts import told_fact
    from gaia_core.cognition.earlier_lookup import refers_to_results
    from gaia_common.utils.founding_docs import named_document
    from gaia_common.utils.host_facts import asks_about_host
    if told_fact(text):
        return "tell"
    if asks_about_host(text):
        return "state"
    if named_document(text):
        return "self"
    if is_conversation_recall(text) or is_conversation_followup(text, history):
        return "recall"
    if is_factual_pushback(text, history):
        return "dispute"
    if refers_to_results(text) or is_knowledge_followup(text, history):
        return "followup"
    return _KEYWORD_LABELS.get(_keyword_intent_classify(text))


def _load(embed_model) -> bool:
    global _examples, _matrix
    if _examples is not None:
        return bool(_examples)
    try:
        with open(EXAMPLES_PATH, encoding="utf-8") as f:
            rows = [r for r in json.load(f) if r.get("label") and r.get("text")]
        _matrix = embed_model.encode([r["text"][:400] for r in rows], normalize_embeddings=True)
        _examples = rows
        logger.info("Intent shadow: %d labeled examples", len(rows))
    except FileNotFoundError:
        _examples = []
        logger.info("Intent shadow: no labeled examples at %s; nothing will be logged", EXAMPLES_PATH)
    except Exception:
        _examples = []
        logger.warning("Intent shadow: could not load examples", exc_info=True)
    return bool(_examples)


def by_embedding(text: str, embed_model) -> tuple:
    """(label, similarity of the nearest example) by the nearest labeled examples."""
    import numpy as np
    v = embed_model.encode([text[:400]], normalize_embeddings=True)[0]
    sims = _matrix @ v
    votes = collections.Counter()
    for j in np.argsort(-sims)[:_K]:
        votes[_examples[j]["label"]] += float(sims[j])
    return votes.most_common(1)[0][0], round(float(sims.max()), 3)


def read(text: str, history: list, embed_model) -> Optional[dict]:
    """The combined reading of one message, or None without examples."""
    with _lock:
        if not _load(embed_model):
            return None
    rule = by_rules(text, history)
    emb, sim = by_embedding(text, embed_model)
    return {"rule": rule, "embed": emb, "embed_sim": sim, "label": rule or emb}


class Reading:
    """This turn's reading, filled in by a background thread."""

    def __init__(self):
        self._done = threading.Event()
        self.value: Optional[dict] = None
        # Both minds' reading (nlu/reading.py), set after the embedding's.
        self._minds_done = threading.Event()
        self.minds: Optional[dict] = None

    def _set_minds(self, value: Optional[dict]) -> None:
        self.minds = value
        self._minds_done.set()

    def wait_minds(self, timeout: float) -> Optional[dict]:
        """Both minds' combined reading (act, sources, depth, agreed, minds),
        or None if it isn't there within `timeout`."""
        self._minds_done.wait(timeout)
        return self.minds

    def _set(self, value: Optional[dict]) -> None:
        self.value = value
        self._done.set()

    def wait(self, timeout: float) -> Optional[dict]:
        self._done.wait(timeout)
        return self.value


def routes_web() -> bool:
    return os.environ.get("INTENT_ROUTES_WEB", "1").lower() in ("1", "true", "yes", "on")


# d3px.5 (2026-12-06), held out by session (the examples are the 847 labels,
# so each was scored against the other sessions only): for skipping the web
# the embedding earns its place beside the minds (434 needless searches
# skipped by the minds alone, 521 with it, none of the 76 needing the web);
# for rescuing a "chat" turn into grounding it doesn't (9 more real lookups,
# 83 needless), so there the minds decide and the embedding is the fallback.
def web_not_needed(reading: Optional[dict], text: str) -> bool:
    """True when the reading says, confidently, that this turn is not a
    question about the world, and no rule says it names one. No reading (no
    examples, no embedding model, too slow): False, routing as before."""
    if not reading or reading.get("label") not in NO_WEB:
        return False
    floor = WEB_FLOOR_BY_LABEL.get(reading["label"], WEB_FLOOR)
    if not (reading.get("rule") or float(reading.get("embed_sim") or 0) >= floor):
        return False
    from gaia_core.cognition.nlu.intent_detection import is_world_question, is_worked_problem
    return not (is_world_question(text or "") or is_worked_problem(text or ""))


# d3px.4: the minds' own reading of the message (nlu/reading.py). Both read
# a source other than the web, each at >= 0.9: held out by session on 847
# labels, with the guards below, together with the embedding's gate it skips
# 519 of 771 searches that weren't needed (the embedding alone 281) and none
# of the 76 that were. The minds read the message alone, without the turn
# before: a link, or a dispute of something she just said, isn't theirs to judge.
MINDS_WEB_FLOOR = float(os.environ.get("INTENT_MINDS_WEB_FLOOR", "0.9"))
_LINK_RE = re.compile(r"https?://|www\.|\b[a-z0-9-]+\.(?:com|org|net|io|gov|edu)\b", re.I)
_PUSHBACK_RE = re.compile(r"^\s*(?:no\b|nope|wasn'?t|didn'?t|isn'?t|aren'?t|doesn'?t|right,|actually|but\b|"
                          r"are you sure|that'?s (?:wrong|not)|i'?m (?:pretty )?sure)", re.I)


def minds_say_no_web(minds: Optional[dict], text: str, history: Optional[list] = None) -> bool:
    """True when both minds read, confidently, a source other than the web."""
    if not minds or minds.get("minds", 0) < 2:
        return False
    each = [r.get("source") for r in minds.get("readings") or []]
    if len(each) < 2 or any(not x or x[0] == "web" or float(x[1]) < MINDS_WEB_FLOOR for x in each):
        return False
    if len({x[0] for x in each}) != 1:
        return False
    text = text or ""
    if _LINK_RE.search(text) or _PUSHBACK_RE.search(text):
        return False
    from gaia_core.cognition.nlu.intent_detection import is_world_question, is_worked_problem
    if is_world_question(text) or is_worked_problem(text):
        return False
    try:
        if by_rules(text, history or []) in ("dispute", "followup", "fact", "lookup"):
            return False
    except Exception:
        return False
    return True


# d3px.4, the chitchat gate's rescue: both minds read a lookup source (web
# or her memory) at >= 0.8. Held out by session on 847 labels: 108 rescues,
# 101 of them needing a lookup; the embedding's rescue finds 32 of those 161.
MINDS_LOOKUP_FLOOR = float(os.environ.get("INTENT_MINDS_LOOKUP_FLOOR", "0.8"))
_LOOKUP_SOURCES = frozenset({"web", "memory"})


def minds_say_look_up(minds: Optional[dict]) -> bool:
    """True when both minds read, confidently, that the answer is looked up."""
    if not minds or minds.get("minds", 0) < 2:
        return False
    each = [r.get("source") for r in minds.get("readings") or []]
    return len(each) >= 2 and all(x and x[0] in _LOOKUP_SOURCES and float(x[1]) >= MINDS_LOOKUP_FLOOR
                                  for x in each)


# d3px.5, Stage 0 grounding (the early KG/vector/web probe): skipped when
# both minds read the same source that needs no lookup, each at >= 0.9.
# Held out on 847 labels: 425 skipped, 6 of 161 that needed a lookup (the
# KnowledgeRouter still grounds later). The embed label it replaces skipped
# 102, 25 of them wrongly.
MINDS_STAGE0_FLOOR = float(os.environ.get("INTENT_MINDS_STAGE0_FLOOR", "0.9"))


def minds_say_no_lookup(minds: Optional[dict], floor: Optional[float] = None) -> Optional[bool]:
    """Whether both minds read, confidently, a source that needs no lookup.
    None when there is no two-mind reading to go by."""
    if not minds or minds.get("minds", 0) < 2:
        return None
    each = [r.get("source") for r in minds.get("readings") or []]
    if len(each) < 2 or any(not x for x in each):
        return None
    return (len({x[0] for x in each}) == 1 and each[0][0] not in _LOOKUP_SOURCES
            and all(float(x[1]) >= (MINDS_STAGE0_FLOOR if floor is None else floor) for x in each))


# d3px.5, the KnowledgeRouter's skip: both minds read the same source needing
# no lookup, each at >= 0.8. With the world-question rule after it, held out
# on 847 labels: 452 skipped, 7 of the 161 needing a lookup; the label with
# every rescue skipped 460, 26 of them wrongly.
MINDS_ROUTER_FLOOR = float(os.environ.get("INTENT_MINDS_ROUTER_FLOOR", "0.8"))


# d3px.5, her tool selector (aidw.1, a Core call on every non-social turn):
# not run when both minds read conversation (act=talk) from a source that
# needs no lookup or tool, each at >= 0.9. Held out on 847 labels: 198 skipped,
# none of the 256 that needed a tool or lookup. The label it replaces skipped
# 71, 11 wrongly (the time, the news, "go take a nap").
MINDS_TALK_FLOOR = float(os.environ.get("INTENT_MINDS_SELECTOR_FLOOR", "0.9"))
_TOOL_SOURCES = frozenset({"live", "web", "memory"})


def minds_say_just_talk(minds: Optional[dict]) -> Optional[bool]:
    """Whether both minds read, confidently, conversation needing no lookup or
    tool. None without a two-mind reading."""
    if not minds or minds.get("minds", 0) < 2:
        return None
    rs = minds.get("readings") or []
    if len(rs) < 2 or any(not r.get("act") or not r.get("source") for r in rs):
        return None
    return all(r["act"][0] == "talk" and float(r["act"][1]) >= MINDS_TALK_FLOOR
               and r["source"][0] not in _TOOL_SOURCES and float(r["source"][1]) >= MINDS_TALK_FLOOR for r in rs)


# d3px.5, thinking: Prime thinks when thinking is asked for, by a person
# ("focus on this") or by her own reading of the message (Azrael, 2026-12-06:
# "not necessarily by a user, but by anything... 'I really need to think about
# that one'"). Her own ask: both minds read depth=think at >= 0.8. Held out on
# 847 labels: 63 of the 94 turns that needed thought, 3 of 753 that didn't;
# the label switch it replaces, 2 of 94 and 16.
MINDS_THINK_FLOOR = float(os.environ.get("INTENT_MINDS_THINK_FLOOR", "0.8"))


def minds_want_to_think(minds: Optional[dict]) -> Optional[bool]:
    """Whether her own reading asks for thought. None without a two-mind reading."""
    if not minds or minds.get("minds", 0) < 2:
        return None
    rs = minds.get("readings") or []
    if len(rs) < 2 or any(not r.get("depth") for r in rs):
        return None
    return all(r["depth"][0] == "think" and float(r["depth"][1]) >= MINDS_THINK_FLOOR for r in rs)


# d3px.5, the semantic probe's grounding (cognitive-index content, per-entity
# web fallback, Stage 0 entities, KG recency): the minds veto it, the label
# sets still allow it. Replacing the label failed live: the minds read a
# question about herself as source=memory, and "What are you built on?" got
# 'Transformer architecture' grounding and answered "my own operating
# system". As a veto (both minds read the same source needing no lookup at
# >= 0.8, or either reads a recitation), held out on 847 labels: needless
# injections 135 -> 44 of 686, self-questions 23 -> 22 of 80, recitations
# 5 -> 1 of 30; turns needing outside facts it served 13 -> 7 of 86 (the
# knowledge router grounds those either way).
MINDS_PROBE_VETO_FLOOR = float(os.environ.get("INTENT_MINDS_PROBE_VETO_FLOOR", "0.8"))


def minds_veto_ground(minds: Optional[dict]) -> bool:
    """True when the minds' reading says the probe's grounding stays out."""
    if not minds or minds.get("minds", 0) < 2:
        return False
    rs = minds.get("readings") or []
    if len(rs) < 2 or any(not r.get("act") or not r.get("source") for r in rs):
        return False
    if any(r["act"][0] == "recite" for r in rs):
        return True
    srcs = {r["source"][0] for r in rs}
    return (len(srcs) == 1 and not srcs & {"web", "memory"}
            and all(float(r["source"][1]) >= MINDS_PROBE_VETO_FLOOR for r in rs))


# The other direction: a question about the world that the chitchat gate
# would leave ungrounded ("What is the boiling point of water at sea
# level?" read as chat by intent, as fact here at 0.42). Fact/lookup
# readings at >= 0.4 were about the world 103 of 118 times (847 labels);
# a wrong one costs a search, a missed one an answer from memory alone.
ABOUT_THE_WORLD = frozenset({"fact", "lookup"})
WORLD_FLOOR = float(os.environ.get("INTENT_WORLD_FLOOR", "0.4"))


def about_the_world(reading: Optional[dict]) -> bool:
    """True when the embedding reads this turn as a question about the world."""
    return bool(reading) and not reading.get("rule") and reading.get("label") in ABOUT_THE_WORLD \
        and float(reading.get("embed_sim") or 0) >= WORLD_FLOOR


def observe(text: str, history: List[dict], session_id: str, source: str, model_pool) -> Reading:
    """Read this turn in the background and log it. The returned Reading
    is filled in when done (value stays None if it can't be read)."""
    out = Reading()
    if not enabled() or not (text or "").strip() or (source or "") in _SKIP_SOURCES:
        out._set(None)
        out._set_minds(None)
        return out
    prev = [h for h in history or [] if isinstance(h, dict) and h.get("role") in ("user", "assistant")][-2:]
    ts = time.time()

    def _run():
        got = None
        try:
            embed = model_pool.get_embed_model(timeout=0, lazy_load=True)
            got = read(text, prev, embed) if embed is not None else None
            # The web gate waits on this reading: publish it before the
            # minds read (their read isn't on the turn's path yet).
            out._set(got)
            # d3px.4 shadow: both minds' reading beside the embedding's.
            minds = None
            try:
                from gaia_core.cognition.nlu.intent_service import read_message
                r = read_message(text)
                out._set_minds(r)
                if r:
                    minds = {k: r[k] for k in ("act", "sources", "depth", "agreed", "minds", "ms")}
                    minds["each"] = {x["mind"]: {ax: [x[ax][0], round(x[ax][1], 3)] for ax in ("act", "source", "depth")}
                                     for x in r["readings"]}
            except Exception:
                logger.debug("Reading (shadow) failed", exc_info=True)
            if got:
                _write({"ts": ts, "session_id": session_id, "source": source, "text": text[:400],
                        "prev_user": next((h.get("content", "")[:200] for h in reversed(prev) if h.get("role") == "user"), ""),
                        **got, "ms": round((time.time() - ts) * 1000), "minds": minds})
        except Exception:
            got = None
            logger.debug("Intent shadow failed (non-fatal)", exc_info=True)
        finally:
            if not out._done.is_set():
                out._set(got)
            if not out._minds_done.is_set():
                out._set_minds(None)

    from gaia_core.models.turn_context import carry_turn
    threading.Thread(target=carry_turn(_run), name="intent-shadow", daemon=True).start()
    return out


def _write(entry: dict) -> None:
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        if os.path.exists(LOG_PATH) and os.path.getsize(LOG_PATH) > _MAX_LOG_BYTES:
            os.replace(LOG_PATH, LOG_PATH + ".1")
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.debug("Intent shadow: could not log: %s", e)


# d3px.5, the reply's shape on the react path (slim prompt or the full one,
# reply budget, recitation at temperature 0) from her reading, not the label.
# The combined reading already takes the careful route on a split (depth
# think, act answer). Held out on 847 labels:
#   slim vs full: wrong on think-turns slimmed + quick ones sent full, label 60+299, minds 17+24
#   budget below what the reply needs: label 162 (78 at <= 256 tokens), minds 4 (0)
#   recitation temperature 0 on a non-recitation: label 10, minds 1; missed 8 vs 7
MINDS_REPLY_CAPS = {"recite": 1024, "make": 8192, "plan": 4096, "think": 4096, "talk": 512}


def minds_reply_shape(minds: Optional[dict]) -> Optional[dict]:
    """{"quick", "recite", "cap"} from the combined reading; None without one."""
    if not minds or not minds.get("act") or not minds.get("depth"):
        return None
    act, think = minds["act"], minds["depth"] == "think"
    if act in ("recite", "make", "plan"):
        cap = MINDS_REPLY_CAPS[act]
    elif think:
        cap = MINDS_REPLY_CAPS["think"]
    else:
        cap = MINDS_REPLY_CAPS.get(act, 2048)
    return {"quick": not think, "recite": act == "recite", "cap": cap}
