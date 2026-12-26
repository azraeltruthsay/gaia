"""Knowledge Router: unified retrieval before any generation.

Runs for all paths (slim and full) so both have grounding data. In order:
the skip gates (where retrieval only adds noise or a better source exists),
what kind of question it is (a dispute, a recall of a conversation, her own
history, a follow-up, a question about what is on screen), the lookup that
kind calls for, and the result attached to the packet as web_grounding.
"""
import logging
from dataclasses import dataclass
from typing import Tuple

import regex as re

from gaia_common.protocols.cognition_packet import DataField
from gaia_common.utils.people import people_answer
from gaia_core.cognition import intent_shadow, outcome_ledger
from gaia_core.cognition.knowledge_router import weakest_last
from gaia_core.cognition.nlu.intent_detection import is_about_asker
from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags

logger = logging.getLogger("GAIA.AgentCore")

# jis: a local file path names its authoritative source (file.read); grounding
# pulled competing journal/mempalace entries the model took as the answer.
_LOCAL_FILE_RE = re.compile(
    # Absolute path with known local root
    r"(?:^|\s)(?:/shared|/gaia|/models|/home|/etc|/tmp|/var|"
    r"/knowledge|/sandbox|/logs|/app|/usr|/opt)/"
    r"[A-Za-z0-9_./\-]+"
    # Or relative path with a file extension
    r"|(?:\b|^)\.{0,2}/[A-Za-z0-9_./\-]+\.(?:md|json|jsonl|yaml|yml|py|sh|toml|txt|log|cfg|ini|tsv|csv|html|xml)\b"
    # Or a bare filename with a code/doc extension (no path)
    r"|(?:^|[\s\"'(])"
    r"[A-Za-z0-9_][A-Za-z0-9_\-]*"
    r"\.(?:md|json|jsonl|yaml|yml|py|sh|toml|txt|log|cfg|ini|tsv|csv)"
    r"\b"
)
_OPINION_MARKERS = (
    "how about you", "what do you think", "what's your take",
    "whats your take", "your thoughts", "your view",
    "your opinion", "your perspective", "your read",
    "what would you say", "in your view", "in your opinion",
    "what's your", "whats your",
)
_PERSONAL_INTENTS = {
    "greeting", "farewell", "gratitude", "smalltalk", "social",
    "chitchat", "acknowledgment", "affirmation", "chat",
}
_PERSONAL_MARKERS = (
    "how are you", "how're you", "how are u", "how you doing",
    "how are things", "how do you feel", "how you feeling",
    "how's it going", "hows it going", "how goes it",
)


@dataclass
class Kinds:
    pushback: bool = False
    conv_recall: bool = False
    own_history: bool = False
    followup: bool = False
    recent_recall: bool = False
    # jqjb: points back at this conversation; its whole record is searched for `topic`.
    this_conversation: bool = False
    # A plain question on something told here: the record joins its grounding
    told_here: bool = False
    topic: str = ""


@dataclass
class Retrieved:
    grounding_ctx: object = None
    memory_answer: bool = False
    kinds: Kinds = None


def _is_personal(user_input: str, plan, intent_reading, goal_inference) -> bool:
    """Personal/chitchat: grounding these retrieved past ops-flavored answers
    from the journal ("I'm awake and running, parked between your messages"),
    a feedback loop that reinforced the flavor. Each rescue below turns a
    "chat" turn that does need a lookup back into one that grounds."""
    kr_intent = str(getattr(plan, "intent", "") if plan else "").lower()
    low = (user_input or "").lower()
    personal = kr_intent in _PERSONAL_INTENTS or any(m in low for m in _PERSONAL_MARKERS)
    # d3px.5: the turn's one reading decides; the label only without it.
    try:
        if intent_reading is not None:
            kr_minds = intent_shadow.minds_say_no_lookup(
                intent_reading.wait_minds(timeout=1.0), floor=intent_shadow.MINDS_ROUTER_FLOOR)
            if kr_minds is not None:
                personal = kr_minds
    except Exception:
        logger.debug("KnowledgeRouter minds reading failed", exc_info=True)
    if personal:
        from gaia_core.cognition.nlu.intent_detection import is_world_question, is_worked_problem
        if is_world_question(user_input or "") or is_worked_problem(user_input or ""):
            # e8hf: classed as chat, but it asks about the world by name;
            # ungrounded, both minds made the facts up.
            personal = False
            logger.info("KnowledgeRouter: chat by intent, but a question about the world: grounding")
        else:
            # 7tdh: "do some research on it", "the <Company> outage last week".
            from gaia_core.cognition.nlu.intent_detection import asks_about_dated_event, asks_to_research
            if asks_to_research(user_input or "") or asks_about_dated_event(user_input or ""):
                personal = False
                logger.info("KnowledgeRouter: chat by intent, but a research request or a dated event: grounding")
    if personal and intent_reading is not None and intent_shadow.routes_web():
        # d3px.5: her reading decides whether a "chat" turn needs a
        # lookup after all; the embedding's nearest examples only
        # without one. Held out by session on 847: the minds rescue
        # 108 (101 needing a lookup), the embedding added 9 more
        # real ones and 83 needless groundings.
        try:
            _minds = intent_reading.wait_minds(timeout=1.0)
            if _minds is not None and _minds.get("readings"):
                if intent_shadow.minds_say_look_up(_minds):
                    personal = False
                    logger.info("KnowledgeRouter: chat by intent, but both minds read source=%s: grounding",
                                "/".join(r["source"][0] for r in _minds["readings"]))
            else:
                reading = intent_reading.wait(timeout=1.0)
                if intent_shadow.about_the_world(reading):
                    personal = False
                    logger.info("KnowledgeRouter: chat by intent, but read as %s (sim=%s): grounding",
                                reading["label"], reading.get("embed_sim"))
        except Exception:
            logger.debug("intent world check failed", exc_info=True)
    if personal:
        # Her own judgement (the goal inference read the conversation): "What
        # is the boiling point of tungsten?" classed as chat was skipped and
        # she said she didn't have the number (2026-12-02).
        try:
            from gaia_core.cognition.goal_detector import needs_outside_world
            if needs_outside_world(goal_inference, wait=0.5) is True:
                personal = False
                logger.info("KnowledgeRouter: chat by intent, but she judged it needs outside knowledge: grounding")
        except Exception:
            logger.debug("model judgement check failed", exc_info=True)
    if personal and len((user_input or "").split()) >= 4:
        # oeql: classed as chat, but about something she studied: her notes answer it.
        try:
            from gaia_core.cognition.knowledge_router import STUDY_STRONG, _query_studies
            if any(r.score >= STUDY_STRONG for r in _query_studies(user_input)):
                personal = False
                logger.info("KnowledgeRouter: chat by intent, but her study notes cover it: grounding")
        except Exception:
            logger.debug("study-notes check failed", exc_info=True)
    if personal:
        logger.info("KnowledgeRouter: skipped — personal/chitchat ('%s')", kr_intent or low[:30])
    return personal


def skip(user_input: str, plan, intent_reading, goal_inference) -> Tuple[bool, bool]:
    """(skip, compose): whether the router stays out; compose = something to
    write (im6c), so nothing is recalled either."""
    from gaia_core.cognition.agent_core import is_relational
    text = user_input or ""
    low = text.lower()
    if _LOCAL_FILE_RE.search(text):
        logger.info("KnowledgeRouter: skipped — user prompt names a local file path; "
                    "file.read is the authoritative source")
        return True, False
    if text and ("http://" in low or "https://" in low):
        # The journal holds records of past attempts at the SAME question, which
        # the model took as ground truth instead of calling web.fetch.
        logger.info("KnowledgeRouter: skipped — user prompt names a URL; web.fetch is the authoritative source")
        return True, False
    if text and any(m in low for m in _OPINION_MARKERS):
        # Stale journal entries are only confabulation fodder for a philosophical chat.
        logger.info("KnowledgeRouter: skipped — user solicits opinion; "
                    "factual retrieval doesn't help a philosophical chat")
        return True, False
    if is_relational(text):
        # 92g3: about the two of them, not the world.
        logger.info("KnowledgeRouter: skipped — about them and her, not the world")
        return True, False
    if people_answer(text):
        logger.info("KnowledgeRouter: skipped — the people wing answers it")
        return True, False
    if is_about_asker(text):
        # 751u: "What do you know about me?" grounded on a Wikipedia page for "me".
        logger.info("KnowledgeRouter: skipped — a question about the asker")
        return True, False
    from gaia_core.cognition.nlu.intent_detection import is_creative_request
    if is_creative_request(text):
        logger.info("KnowledgeRouter: skipped — something to compose, not look up")
        return True, True
    from gaia_core.cognition.nlu.intent_detection import is_self_review
    if is_self_review(text):
        # afsf: her own turns answer it; nothing looked up or recalled.
        logger.info("KnowledgeRouter: skipped — a review of her own turns or work")
        return True, True
    return _is_personal(user_input, plan, intent_reading, goal_inference), False


def kinds(user_input: str, history, lookup_recalled, session_id: str = "") -> Kinds:
    """What kind of question it is; each kind is grounded its own way, and the
    chitchat and intent gates don't apply to them."""
    from gaia_core.cognition.nlu.intent_detection import (
        is_conversation_followup, is_conversation_recall, is_factual_pushback,
        is_knowledge_followup, is_own_history, is_recent_recall, mentions_a_conversation,
        research_followup)
    k = Kinds()
    # 8xr4.19: a dispute of her last answer is grounded on the web from the
    # whole exchange (her memory holds the answer being disputed). 02m5: unless
    # it disputes her memory of a conversation; the record answers that.
    k.pushback = is_factual_pushback(user_input, history) and not mentions_a_conversation(user_input)
    # 6qzb: "What did we talk about regarding X?" is answered from the record.
    k.conv_recall = not k.pushback and (is_conversation_recall(user_input)
                                        or is_conversation_followup(user_input, history))
    # 8wom.5: her own past is answered from the primer Azrael approved.
    k.own_history = not k.pushback and not k.conv_recall and is_own_history(user_input)
    # 8xr4.20: a follow-up takes its subject from the last exchange.
    k.followup = (not k.pushback and not k.conv_recall and not k.own_history
                  and (is_knowledge_followup(user_input, history)
                       or research_followup(user_input, history)))
    # vdaj: "what were we just talking about?" is answered by the turns on screen.
    k.recent_recall = not lookup_recalled and is_recent_recall(user_input)
    if lookup_recalled or k.recent_recall:
        k.pushback = k.conv_recall = k.followup = k.own_history = False
    _this_conversation(k, user_input, history, lookup_recalled, session_id)
    return k


def _with_record(ctx, session_id: str, user_input: str, history, topic: str):
    """The record's exchanges first, then whatever the usual path found."""
    try:
        from gaia_core.cognition.knowledge_router import recall_conversation
        rec = recall_conversation(session_id, user_input, history, topic=topic, this_conversation=True,
                                  told=True)
    except Exception:
        logger.debug("record for a told-here question failed", exc_info=True)
        return ctx
    if rec is None or not getattr(rec, "results", None):
        return ctx
    if ctx is None or not hasattr(ctx, "results"):
        return rec
    ctx.results = list(rec.results) + list(ctx.results)
    if "conversation" not in ctx.sources_queried:
        ctx.sources_queried = ["conversation"] + list(ctx.sources_queried)
    return ctx


def _this_conversation(k: Kinds, user_input: str, history, lookup_recalled, session_id: str) -> None:
    """jqjb (THIS_CONVERSATION_RECALL): a question about something said earlier
    in this conversation searches this session's own record, whatever its intent.
    "What was the locker code again?" was classed chat, skipped as chitchat, and
    the trim had cut the turn that held it. A topic-less "where were we?" stays
    with the turns on screen (vdaj)."""
    try:
        from gaia_core.cognition import this_conversation as tc
        if not tc.enabled() or lookup_recalled or k.pushback or k.own_history or not session_id:
            return
        if k.recent_recall and not tc.topic(user_input):
            return
        if not tc.refers_back(user_input, session_id, history):
            # sj4e: a follow-up on something told here ("what did it open?" in
            # a story they made up) keeps its follow-up grounding, and the
            # record joins it; it took only the web's "Odile" results.
            if not (k.conv_recall or k.recent_recall) and tc.told_plain(user_input, session_id, history):
                k.told_here = True
                k.topic = tc.topic(user_input)
                if k.followup and tc.in_a_story(user_input, history):
                    # j80s: a story's follow-up has nothing on the web; its
                    # web results ("Odile" pages) were kept as lookups.
                    k.followup = False
                logger.info("KnowledgeRouter: asks about something told here; the record joins grounding for %r",
                            k.topic)
            return
        k.conv_recall = k.this_conversation = True
        k.followup = k.recent_recall = False
        k.topic = tc.topic(user_input)
        logger.info("KnowledgeRouter: refers back to this conversation; searching its record for %r",
                    k.topic or "(latest)")
    except Exception:
        logger.debug("this-conversation check failed", exc_info=True)


def note_pushback(session_id: str, packet, user_input: str, history) -> None:
    """gjuh.2: a dispute is the strongest signal the last answer went wrong; the
    miner joins it to that turn's records, and it is a strike on that answer."""
    outcome_ledger.record_pushback(session_id, packet.header.packet_id, user_input)
    try:
        from gaia_core.cognition import transmission
        last = next((h.get("content") or "" for h in reversed(history or [])
                     if isinstance(h, dict) and h.get("role") == "assistant"), "")
        transmission.note_pushback(session_id, last)
    except Exception:
        logger.debug("transmission pushback note failed", exc_info=True)


def _ground_pushback(history, user_input: str):
    """(ctx, disputed answer). The disputed question and the turn before it
    carry the subject ("Who forged it?" alone searched "forged Avalon")."""
    from gaia_core.cognition.knowledge_router import disputed_exchange, ground_conversation
    disputed_q, disputed = disputed_exchange(history, user_input)
    uturns = [h.get("content") or "" for h in history if isinstance(h, dict) and h.get("role") == "user"]
    k = (max(i for i, t in enumerate(uturns) if t.strip() == disputed_q)
         if disputed_q and any(t.strip() == disputed_q for t in uturns)
         else len(uturns) - 1)
    ctx = ground_conversation(uturns[max(0, k - 1):k + 1] + [user_input], reason="pushback")
    if not ctx.has_grounding:
        # 8xr4.25: an empty search left Prime with only the user's claim. One retry, asked as-is.
        ctx = ground_conversation([user_input], reason="pushback retry", context_turns=[disputed_q])
    return ctx, disputed


def _ground_followup(history, user_input: str):
    """The subject comes from the earlier turns: the user's words, plus the names
    the conversation keeps returning to (2vei: not every name of her last answer)."""
    from gaia_core.cognition.knowledge_router import followup_context, ground_conversation
    from gaia_core.memory.session_manager import _strip_mind_tag
    recent = [h for h in history if isinstance(h, dict) and h.get("role") in ("user", "assistant")][-3:]
    context = followup_context(recent, strip=lambda t: _strip_mind_tag(strip_think_tags(t)))
    return ground_conversation([user_input], reason="follow-up", context_turns=context)


def _recall_unless_talk(user_input: str, intent_reading, compose: bool):
    """(ctx, memory_answer). 0vuz: skipped as chat, but if she looked this
    question up before, her memory of it still answers (no web). Not for
    something to compose (im6c). Not for talk either: "Thanks!" had been looked
    up once, never confirmed, and was searched on the web again (2026-12-06),
    while both minds read it as conversation."""
    talk = None
    if intent_reading is not None:
        from gaia_core.cognition.intent_shadow import minds_say_just_talk
        talk = minds_say_just_talk(intent_reading.wait_minds(timeout=1.0))
    if talk:
        logger.info("KnowledgeRouter: no recall — both minds read conversation")
        return None, False
    if compose:
        return None, False
    from gaia_core.cognition.knowledge_router import recall_answer
    ctx = recall_answer(user_input)
    return ctx, ctx is not None


def web_vetoes(user_input: str, history, session_id: str, knowledge_base_name, intent_reading,
               goal_inference, pushback: bool) -> bool:
    """True when the web stays out of this lookup (her memory and documents are still searched)."""
    veto = False
    # 2026-11-17: their own world isn't on the web: names they made up, or
    # telling (not asking) inside a knowledge-base persona.
    try:
        from gaia_core.cognition.nlu.intent_detection import mentions_own_name, own_names
        if (mentions_own_name(user_input, own_names(history, user_input))
                or (bool(knowledge_base_name) and "?" not in (user_input or ""))):
            logger.info("KnowledgeRouter: no web — their own world (kb=%s)", knowledge_base_name)
            veto = True
    except Exception:
        logger.debug("own-world check failed", exc_info=True)
    # d3px: read by meaning, not about the world ("Exactly! Well said! :)");
    # a letter count is answered by her own working.
    try:
        from gaia_core.cognition.letter_count import letter_question
        if letter_question(user_input or ""):
            veto = True
            logger.info("KnowledgeRouter: no web — a letter count, worked out by her")
        elif intent_reading is not None and intent_shadow.routes_web():
            reading = intent_reading.wait(timeout=1.0)
            if intent_shadow.web_not_needed(reading, user_input or ""):
                veto = True
                logger.info("KnowledgeRouter: no web — read as %s (rule=%s, sim=%s)",
                            reading["label"], reading.get("rule"), reading.get("embed_sim"))
            else:
                # d3px.4: both minds' reading, where the embedding's isn't sure.
                minds = intent_reading.wait_minds(timeout=1.0)
                if intent_shadow.minds_say_no_web(minds, user_input or "", history):
                    veto = True
                    logger.info("KnowledgeRouter: no web — both minds read source=%s",
                                minds["readings"][0]["source"][0])
    except Exception:
        logger.debug("intent web check failed", exc_info=True)
    # Her own heartbeat notes went to five search engines (2026-12-02).
    try:
        from gaia_core.cognition.heartbeat import HEARTBEAT_SESSION_ID
        if session_id == HEARTBEAT_SESSION_ID:
            veto = True
            logger.info("KnowledgeRouter: no web — her own heartbeat thinking")
    except Exception:
        pass
    # 2026-12-02: a person's own words go to a search engine only when they ask about the world.
    try:
        from gaia_core.cognition.nlu.intent_detection import web_unwarranted
        stays_home = web_unwarranted(user_input or "", pushback=bool(pushback))
        if stays_home:
            veto = True
            logger.info("KnowledgeRouter: no web — %s", stays_home)
    except Exception:
        logger.debug("web gate failed", exc_info=True)
    # Her own judgement (the goal inference): "no" keeps it home, except for
    # what changes in the world, worked problems, an explicit lookup and a
    # disputed fact. The privacy floor applies either way (2026-12-02).
    try:
        from gaia_core.cognition.goal_detector import needs_outside_world
        from gaia_core.cognition.nlu.intent_detection import (
            asks_about_dated_event, asks_to_look_up, asks_to_research, is_current_question, is_worked_problem)
        needs = needs_outside_world(goal_inference, wait=0.5)
        u = user_input or ""
        if needs is False and not (pushback or is_current_question(u) or is_worked_problem(u) or asks_to_look_up(u)
                                   or asks_to_research(u) or asks_about_dated_event(u)):
            veto = True
            logger.info("KnowledgeRouter: no web — she judged it needs nothing outside her memory")
        elif needs is not None:
            logger.info("KnowledgeRouter: her web judgement: %s", "needs outside" if needs else "no (overridden)")
    except Exception:
        logger.debug("model web judgement unavailable", exc_info=True)
    # l474: in a project's channel most messages are ideas. "What about a game
    # where you play as the ghost of a lighthouse keeper?" went to the web and
    # she listed existing games instead of taking up the idea (as tool routing
    # already does there, an explicit ask still looks it up).
    if not veto:
        try:
            from gaia_core.cognition.nlu.intent_detection import (
                asks_to_look_up, asks_to_research, is_current_question)
            from gaia_core.cognition.turn.tool_routing import in_project_channel
            u = user_input or ""
            if in_project_channel(session_id) and not (
                    asks_to_look_up(u) or asks_to_research(u) or is_current_question(u)):
                veto = True
                logger.info("KnowledgeRouter: no web — a project channel, nobody asked for a lookup (l474)")
            elif not (asks_to_look_up(u) or asks_to_research(u)):
                from gaia_core.cognition.this_conversation import in_a_story
                if in_a_story(u, history):
                    veto = True
                    logger.info("KnowledgeRouter: no web — a story they're making up (j80s)")
        except Exception:
            logger.debug("project-channel web check failed", exc_info=True)
    return veto


def _result_entry(r) -> dict:
    if r.source == "memory":
        # 0vuz: remembered lookups keep their provenance so the prompt can cite
        # them (title, date) and flag ones due for a re-check.
        return {"title": r.title or r.source, "snippet": r.content, "url": r.url,
                "remembered": True, "retrieved_at": r.retrieved_at, "stale": r.stale,
                "memory_id": r.memory_id, "trust": r.trust_tier}
    if r.source == "conversation":  # 6qzb: a past exchange, kept apart from sources
        return {"title": r.title, "snippet": r.content, "url": "",
                "conversation": True, "retrieved_at": r.retrieved_at}
    if r.source == "study":  # oeql: her study notes, cited by topic and page
        return {"title": r.title, "snippet": r.content, "url": r.url, "study": True, "trust": r.trust_tier}
    if r.source == "history":  # 8wom.7: a section of her history, whole
        return {"title": r.title, "snippet": r.content, "url": "", "history": True, "trust": r.trust_tier}
    return {"title": r.source, "snippet": r.content, "url": r.url,
            "memory_id": r.memory_id, "trust": r.trust_tier, "read": getattr(r, "read", False)}


def _drop_web_grounding(packet) -> bool:
    before = len(packet.content.data_fields)
    packet.content.data_fields = [df for df in packet.content.data_fields
                                  if getattr(df, "key", "") != "web_grounding"]
    return len(packet.content.data_fields) < before


def attach(packet, ctx, user_input: str, k: Kinds, memory_answer: bool, disputed: str, session_id: str) -> None:
    if ctx and ctx.has_grounding:
        if not k.pushback:
            disputed = ""
        if (k.pushback or k.followup or memory_answer or k.conv_recall or k.own_history
                or (k.told_here and any(r.source == "conversation" for r in ctx.results))):
            # yj81.1: a told-here question whose record was found, too.
            # The semantic probe's per-entity search came first and the prompt
            # builder renders only the first web_grounding; a question-level
            # result beats per-entity results.
            if _drop_web_grounding(packet):
                logger.info("KnowledgeRouter: conversation grounding replaces the per-entity web fallback")
        packet.content.data_fields.append(DataField(
            key="web_grounding",
            value={user_input[:50]: {
                "results": [_result_entry(r) for r in weakest_last(ctx.results)[:3]],
                "source": f"knowledge_router:{','.join(ctx.sources_queried)}",
                "query": user_input[:120],
                # 6afh: the question lookup memory was asked; answer feedback is filed under it.
                "memory_query": getattr(ctx, "query", "") or user_input,
                "disputed_answer": re.sub(r"^\s*\[[A-Za-z ]+\]\s*", "", strip_think_tags(disputed))[:300],
                "followup": k.followup,
                "conversation": k.conv_recall,
            }},
            type="json", source="knowledge_router"))
        logger.info("KnowledgeRouter: %d results (%s) in %.0fms",
                    len(ctx.results), ",".join(ctx.sources_queried), ctx.elapsed_ms)
    elif k.conv_recall and ctx is not None:
        # 6qzb: the record was searched and holds nothing on it. That is the
        # answer, stated as a fact (left empty, Core promised a look and stopped).
        from gaia_core.cognition.agent_core import _conversation_count
        from gaia_core.cognition.nlu.intent_detection import conversation_topic
        _drop_web_grounding(packet)
        q = getattr(ctx, "query", "") or ""
        packet.content.data_fields.append(DataField(
            key="web_grounding",
            value={user_input[:50]: {
                "results": [], "conversation": True,
                "topic": k.topic or conversation_topic(user_input),
                "day": q if re.fullmatch(r"\d\d-\d\d", q) else "",
                # none at all: this is their first conversation
                "on_record": _conversation_count(session_id),
                "source": "knowledge_router:conversation",
                "query": user_input[:120]}},
            type="json", source="knowledge_router"))
        logger.info("KnowledgeRouter: no earlier exchange about %r on record", ctx.query)
    elif ctx is not None:
        # A knowledge gap: affect appraisal (P0) pulls curiosity toward it.
        try:
            from gaia_core.cognition.affect_appraiser import note_knowledge_gap
            note_knowledge_gap(user_input)
        except Exception:
            pass


def run(user_input: str, session_id: str, packet, plan, history, knowledge_base_name, *,
        intent_reading, goal_inference, lookup_recalled, web_pre_executed) -> Retrieved:
    # Affect engagement hook (l11): every user turn stamps conversation recency,
    # before any gate (the gates decide retrieval, not whether the turn happened).
    try:
        from gaia_core.cognition.affect_appraiser import note_engagement
        note_engagement(user_input or "")
    except Exception:
        pass
    skipped, compose = skip(user_input, plan, intent_reading, goal_inference)
    k = kinds(user_input, history, lookup_recalled, session_id)
    if k.pushback:
        note_pushback(session_id, packet, user_input, history)
    out = Retrieved(kinds=k)
    try:
        disputed = ""
        ctx = None
        if lookup_recalled:
            pass  # answered from the earlier search (bxzc)
        elif k.recent_recall:
            logger.info("KnowledgeRouter: skipped — asks about this conversation; the visible turns answer it")
        elif k.pushback:
            ctx = None
            from gaia_core.cognition import conversation_grounding as cg
            if cg.pushback_first_enabled():
                # fhp1: "Wasn't it Chief Maddox?" in their story: what was said here answers it.
                ctx, _ = cg.ground_pushback(session_id, history, user_input)
            if ctx is None:
                ctx, disputed = _ground_pushback(history, user_input)
            else:
                from gaia_core.cognition.knowledge_router import disputed_exchange
                disputed = disputed_exchange(history, user_input)[1]
        elif k.conv_recall:
            from gaia_core.cognition.knowledge_router import recall_conversation
            ctx = (recall_conversation(session_id, user_input, history, topic=k.topic, this_conversation=True)
                   if k.this_conversation else recall_conversation(session_id, user_input, history))
        elif k.own_history:
            from gaia_core.cognition.knowledge_router import recall_own_history
            ctx = recall_own_history(user_input)
        elif k.followup:
            ctx = _ground_followup(history, user_input)
        elif skipped:
            ctx, out.memory_answer = _recall_unless_talk(user_input, intent_reading, compose)
        else:
            from gaia_core.cognition.knowledge_router import ground_query
            no_web = web_vetoes(user_input, history, session_id, knowledge_base_name, intent_reading,
                                goal_inference, k.pushback)
            logger.info("KnowledgeRouter: calling ground_query for '%s' (intent=%s)",
                        user_input[:50], plan.intent if plan else "?")
            ctx = ground_query(query=user_input, intent=plan.intent if plan else "other",
                               # gwrg: a third search of the same question added nothing
                               skip_web=(web_pre_executed or no_web))
        if k.told_here and not k.conv_recall:
            ctx = _with_record(ctx, session_id, user_input, history, k.topic)
        out.grounding_ctx = ctx
        outcome_ledger.record_lookup(
            session_id, packet.header.packet_id,
            mode=("earlier_lookup" if lookup_recalled else "visible_turns" if k.recent_recall
                  else "pushback" if k.pushback else "conversation" if k.conv_recall
                  else "history" if k.own_history
                  else "follow-up" if k.followup
                  else "recall" if skipped else "ground"),
            query=getattr(ctx, "query", "") or user_input,
            ctx=ctx)
        attach(packet, ctx, user_input, k, out.memory_answer, disputed, session_id)
    except Exception:
        logger.debug("Knowledge router failed (non-blocking)", exc_info=True)
    return out
