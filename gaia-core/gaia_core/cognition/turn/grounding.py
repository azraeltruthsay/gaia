"""Stage 0: neural grounding (pre-cognition context injection).

Entities are extracted and probed KG → vector → web; the result is the turn's
grounding context. Each gate below skips it where it only adds noise; the
first that fires is the reason.
"""
import logging
import re
import time
from typing import Optional

logger = logging.getLogger("GAIA.AgentCore")

# 5wo: the user named a local file path. file.read is the right source; web/KG
# grounding returned board-game and Claude Monet noise that polluted Prime's
# context and made it pick wrong paths.
LOCAL_FILE_RE = re.compile(
    r"(?:^|\s)(?:/shared|/gaia|/models|/home|/etc|/tmp|/var|"
    r"/knowledge|/sandbox|/logs|/app|/usr|/opt)/"
    r"[A-Za-z0-9_./\-]+"
    r"|(?:\b|^)\.{0,2}/[A-Za-z0-9_./\-]+\.(?:md|json|jsonl|yaml|yml|py|sh|toml|txt|log|cfg|ini|tsv|csv|html|xml)\b"
    r"|(?:^|[\s\"'(])"
    r"[A-Za-z0-9_][A-Za-z0-9_\-]*"
    r"\.(?:md|json|jsonl|yaml|yml|py|sh|toml|txt|log|cfg|ini|tsv|csv)"
    r"\b"
)

_CHITCHAT_MARKERS = (
    "good morning", "good evening", "good night",
    "good afternoon", "hello", "hi ", "hey ", "hiya",
    "how are you", "how's it going", "what's up", "whats up",
    "thanks", "thank you", "ty ", "thx", "cool", "nice",
    "ok", "okay", "sure", "yep", "yeah", "nope", "no thanks",
)
_CHITCHAT_PHRASES = ("hi", "hey", "yo", "sup", "thanks", "thx", "ok", "okay", "k", "yes", "no")
# Open-ended philosophical / opinion-soliciting phrases: the user asks for her
# view, not a lookup. Web results for fragments of these produced confabulation
# fodder (Howeidi/AGI, "wrestling" → pro wrestling).
_OPINION_MARKERS = (
    "how about you", "what do you think", "what's your take",
    "whats your take", "your thoughts", "your view",
    "your opinion", "your perspective", "your read",
    "what would you say", "in your view", "in your opinion",
    "what's your", "whats your",
)
_CONVERSATIONAL_INTENTS = ("chat", "greeting", "identity", "time", "status", "recitation")

_SKIP_LOG = {
    "local_file": "Stage 0 Grounding skipped: user prompt names a local file path — file.read is the right source",
    "url": "Stage 0 Grounding skipped: user prompt names a URL — web.fetch is the right source",
    "chitchat": "Stage 0 Grounding skipped: short conversational prompt (no entities worth grounding)",
    "followup": "Stage 0 Grounding skipped: follow-up on the last exchange — grounded from the conversation",
}


def names_local_file(user_input: str) -> bool:
    return bool(LOCAL_FILE_RE.search(user_input or ""))


def names_url(user_input: str) -> bool:
    """Explicit URLs are fetch territory (same as the KnowledgeRouter's URL gate)."""
    low = (user_input or "").lower()
    return "http://" in low or "https://" in low


def is_chitchat(user_input: str) -> bool:
    """Chit-chat or an open-ended question asking her view. "Still wrestling with
    the possibility or impossibility of AGI. How about you?" once extracted
    "AGI. How" as an entity, whose top web hit was an Egyptian general. The
    intent classifier hasn't run yet here, and this skips 4-6 s of probes."""
    if not user_input:
        return False
    s = user_input.strip()
    low = s.lower()
    starts = any(low.startswith(m) for m in _CHITCHAT_MARKERS)
    return low in _CHITCHAT_PHRASES or (len(s) < 80 and starts) or asks_her_view(low)


def asks_her_view(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _OPINION_MARKERS)


def intent_says_skip(intent_reading, early_intent: str) -> bool:
    """d3px.5: the turn's one reading decides; the embed label only when the
    minds haven't read it in time (aba: the label skip-set before that)."""
    minds_skip = None
    try:
        if intent_reading is not None:
            from gaia_core.cognition import intent_shadow
            minds_skip = intent_shadow.minds_say_no_lookup(intent_reading.wait_minds(timeout=1.2))
    except Exception:
        logger.debug("Stage 0 minds reading failed", exc_info=True)
    if minds_skip is not None:
        if minds_skip:
            logger.info("Stage 0 Grounding skipped: both minds read a source that needs no lookup")
        return minds_skip
    if early_intent in _CONVERSATIONAL_INTENTS:
        logger.info("Stage 0 Grounding skipped: early intent estimate '%s' is conversational", early_intent)
        return True
    return False


def is_followup(agent, user_input: str, session_id: str) -> bool:
    """8xr4.20: "Where did he get the sword?" has no entities of its own (Stage 0
    searched "he" and "sword": Onimusha and Roblox codes). The KnowledgeRouter
    grounds these from the whole exchange instead."""
    try:
        from gaia_core.cognition.nlu.intent_detection import is_factual_pushback, is_knowledge_followup
        hist = agent.session_manager.get_history(session_id)
        return bool(is_knowledge_followup(user_input, hist) or is_factual_pushback(user_input, hist))
    except Exception:
        logger.debug("Stage 0 follow-up check failed", exc_info=True)
        return False


def skip_reason(agent, user_input: str, session_id: str, intent_reading, early_intent) -> Optional[str]:
    """The first gate that fires, or None to ground."""
    if names_local_file(user_input):
        return "local_file"
    if names_url(user_input):
        return "url"
    if is_chitchat(user_input):
        return "chitchat"
    if intent_says_skip(intent_reading, early_intent):
        return "intent"
    if is_followup(agent, user_input, session_id):
        return "followup"
    return None


def ground(agent, user_input: str, session_id: str, own_names, intent_reading, early_intent,
           constants: dict):
    """The grounding context, or None."""
    cfg = constants.get("GROUNDING", {})
    if not cfg.get("enabled", False):
        return None
    reason = skip_reason(agent, user_input, session_id, intent_reading, early_intent)
    if reason:
        if reason in _SKIP_LOG:
            logger.info(_SKIP_LOG[reason])
        return None
    try:
        t0 = time.perf_counter()
        from gaia_core.cognition.nlu.intent_detection import extract_entities_neural
        entities = extract_entities_neural(user_input, max_entities=cfg.get("max_entities", 5))
        if not entities:
            logger.debug("Stage 0 Grounding: no entities extracted")
            return None
        from gaia_core.cognition.knowledge_router import _about_the_user
        # Their own made-up names: KG and vector, never the web.
        from gaia_core.cognition.nlu.intent_detection import is_own_name
        external = not _about_the_user(user_input) and not all(
            is_own_name(str(e), own_names) for e in entities)
        context = agent._run_grounding_probes(entities, session_id, external=external)
        logger.info("Stage 0 Grounding: %d entities → %d grounded (%.0fms)",
                    len(entities), len(context), (time.perf_counter() - t0) * 1000)
        return context
    except Exception:
        logger.debug("Stage 0 Grounding failed (non-blocking)", exc_info=True)
        return None


# --- The semantic probe's grounding, attached once the packet exists ----------------------

# ar2: one skip-list for the probe's CIL and web grounding, for intents where
# grounding conflicts with self-knowledge (the cognitive index leaked service
# blueprints into identity answers); the auto/KG grounding allows time and status.
_PROBE_WEB_SKIP = {"recitation", "greeting", "identity", "time", "chat", "status", "clarification"}
_PROBE_AUTO_SKIP = {"recitation", "greeting", "identity", "chat", "clarification"}

_WEB_SKIP_LOG = {
    "opinion": "Web grounding skipped: user solicits opinion — factual lookup doesn't help",
    "url": "Web grounding skipped: user prompt names a URL — web.fetch is the right source",
    "local_file": "Web grounding skipped: user prompt names a local file path — file.read is the right source",
}


def _web_skip(prompt: str) -> Optional[str]:
    """jis: a named file or URL is file.read / web.fetch territory, and web
    results injected first override her choosing the tool; asked her view, a
    lookup doesn't help."""
    if asks_her_view(prompt):
        return "opinion"
    if names_url(prompt):
        return "url"
    if names_local_file(prompt):
        return "local_file"
    return None


def _field(packet, key, value, type_, source):
    from gaia_common.protocols.cognition_packet import DataField
    packet.content.data_fields.append(DataField(key=key, value=value, type=type_, source=source))


def attach(packet, probe_result, grounding_context, user_input: str, *, early_intent, intent_reading) -> None:
    """The probe's CIL and web grounding, Stage 0's neural grounding and the
    KG's recent facts (hkv), each where it helps."""
    intent = str(getattr(getattr(packet, 'intent', None), 'user_intent', '') or '').lower()
    # aba: the real classifier hasn't run yet; the early estimate stands in.
    intent = intent or early_intent or ""
    veto = False   # d3px.5: the minds veto the probe's grounding
    try:
        if intent_reading is not None:
            from gaia_core.cognition import intent_shadow
            veto = intent_shadow.minds_veto_ground(intent_reading.wait_minds(timeout=1.0))
    except Exception:
        logger.debug("probe grounding minds reading failed", exc_info=True)
    web_ok = intent not in _PROBE_WEB_SKIP and not veto
    auto_ok = intent not in _PROBE_AUTO_SKIP and not veto
    if veto:
        logger.info("Probe grounding: off — both minds read no lookup needed")
    skip = _web_skip(getattr(getattr(packet, 'content', None), 'original_prompt', '') or '')

    cil = getattr(probe_result, 'cil_grounding', None) if probe_result else None
    if cil and web_ok:
        _field(packet, 'cil_grounding', cil, 'json', 'cognitive_index')
        logger.info("CIL grounding injected: %d entities → %s", len(cil), list(cil.keys()))
    elif cil:
        logger.info("CIL grounding skipped for intent=%s", intent)
    web = getattr(probe_result, 'web_grounding', None) if probe_result else None
    if web and web_ok and not skip:
        _field(packet, 'web_grounding', web, 'json', 'web_search_fallback')
        logger.info("Web fallback grounding injected: %d entities → %s", len(web), list(web.keys()))
    elif web and skip:
        logger.info(_WEB_SKIP_LOG[skip])
    if probe_result:
        packet.metrics.semantic_probe = probe_result.to_metrics_dict()

    if grounding_context and auto_ok:
        _field(packet, 'auto_grounding', grounding_context, 'json', 'neural_grounding_stage0')
        logger.info("Neural grounding injected: %d entities → %s", len(grounding_context), list(grounding_context.keys()))
    elif grounding_context:
        logger.info("Neural grounding skipped for intent=%s", intent)
    if auto_ok:   # hkv: recent, decay-scored KG facts about what was just mentioned
        try:
            from gaia_core.cognition.kg_recency_grounding import recency_grounding_for_prompt
            recent = recency_grounding_for_prompt(user_input or "")
            if recent:
                _field(packet, 'kg_recency_grounding', recent, 'string', 'knowledge_graph_stage8')
                logger.info("KG recency grounding injected (%d chars)", len(recent))
        except Exception:
            logger.debug("KG recency grounding failed", exc_info=True)
