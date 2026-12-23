"""Responder model selection.

Role keys: "core" = Core/Operator (intent, tools, summaries, short answers);
"prime"/"cpu_prime" = Prime/Thinker (polished or heavy answers, GPU or CPU);
"oracle" = cloud escalation. In order: a media payload pins Core; a focus
request shifts gears to Prime; a persona/KB or role-play turn escalates to
Prime when Prime holds the GPU; a "prime:" prefix; GAIA_BACKEND (auto = the
mind on the GPU); Core by default; then whatever can be loaded.
"""
import logging
import os
import re
import time
from typing import Optional

from gaia_common.utils.error_logging import log_gaia_error
from gaia_common.utils.flag_defaults import gaia_backend

logger = logging.getLogger("GAIA.AgentCore")

_FACTUAL_PATTERNS = (
    "who is", "what is", "where is", "when did", "how many",
    "name of", "tell me what time", "tell me the time",
    "what time", "what date", "the time?",
    "current date", "current time", "date and time", "time and date",
    "what day", "today's date", "right now",
)
_TRIVIAL_PHRASES = (
    r"\bhello\b", r"\bhi\b", r"\bhey\b", r"\bstatus\b", r"\buptime\b",
    r"\bwho are you\b", r"\bhow are you\b",
    r"\bgood morning\b", r"\bgood afternoon\b", r"\bgood evening\b", r"\bgood night\b",
    r"\bthanks\b", r"\bthank you\b",
)
# Anaphoric references need the conversation, so they are never trivial.
_FOLLOWUP_SIGNALS = (
    "the poem", "that poem", "the stanza", "that stanza",
    "the last line", "the first line", "the second",
    "the third", "the fourth", "the fifth",
    "second-to-last", "second to last",
    "what does", "what did", "what was",
    "which line", "which stanza", "which verse",
    "you just", "you recited", "you said", "you mentioned",
    "that text", "the text", "the passage",
    "in that", "from that", "about that",
)
_ROLEPLAY_PATTERNS = (
    r'\bspeak\s+(?:as|in[-\s]character)\b',
    r'\b(?:as|like|playing|roleplay|role[-\s]?play)\b[^.?!]*\bcharacter\b',
    r'\bin[-\s]character\b',
    r'\bwhat\s+would\s+\w+\s+say\b',
    r'\brespond\s+as\s+\w+\b',
)
_PRIME_PREFIXES = ("thinker:", "[thinker]", "::thinker", "prime:", "[prime]", "::prime")


def pin_for_media(attachments, metadata) -> Optional[str]:
    """8ki/aof: image or audio needs the multimodal Core; pinned early so no
    escalation strips the modality by routing to a text-only tier."""
    has_image = any(
        ((a.get("mime", "") if isinstance(a, dict) else getattr(a, "mime", "")) or "").startswith("image/")
        for a in (attachments or []))
    has_audio = bool((metadata or {}).get("_audio_payloads"))
    if has_image or has_audio:
        logger.info("%s payload(s) present — pinning selected_model_name='core' (multimodal)",
                    "image" if has_image else "audio")
        return "core"
    return None


def orchestrator() -> str:
    return os.getenv("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")


def gear_now():
    """The lifecycle state ("awake", "focusing", ...), or None when unreadable."""
    try:
        import httpx
        st = httpx.get(f"{orchestrator()}/lifecycle/state", timeout=8)
        if st.status_code == 200:
            return str(st.json().get("state") or "").lower() or None
    except Exception:
        pass
    return None


def shift_to_focusing():
    """Generator: AWAKE → FOCUSING through the orchestrator (Core to the CPU as
    observer, Prime to the GPU). Returns "focusing", "timeout", "rejected" or
    "error"; the caller says what happens instead."""
    try:
        import httpx
        resp = httpx.post(f"{orchestrator()}/consciousness/focusing", json={}, timeout=30)
        if resp.status_code != 200:
            logger.warning("FOCUSING transition rejected: %s", resp.text[:200])
            return "rejected"
        logger.info("FOCUSING transition requested, waiting for Prime on GPU...")
        yield {"type": "token", "value": "[(i) Shifting consciousness...]\n"}
        yield {"type": "flush"}
        # The lifecycle state is the authority: it turns FOCUSING only once
        # Prime is loaded on the GPU (/status's gpu_state could read
        # "focusing" with Prime in standby, and the turn fell to Groq).
        # The full shift takes ~3–4 minutes.
        deadline = time.time() + 300.0
        while time.time() < deadline:
            time.sleep(3)
            if gear_now() == "focusing":
                logger.info("FOCUSING mode active — Prime on GPU")
                yield {"type": "token", "value": "[(i) FOCUSING mode active — Prime on GPU.]\n"}
                yield {"type": "flush"}
                return "focusing"
        logger.warning("FOCUSING transition timed out")
        return "timeout"
    except Exception as err:
        logger.warning("FOCUSING transition failed: %s", err)
        return "error"


_FOCUS_FALLBACK = {
    "rejected": "[(i) Could not enter FOCUSING mode — using Core.]\n",
    "timeout": "[(i) FOCUSING transition timed out — using Core instead.]\n",
    "error": "[(i) FOCUSING unavailable — using Core.]\n",
}


def focus(text_lower: str, source):
    """Generator: an explicit focus request shifts to FOCUSING and returns
    "prime" once the lifecycle state says so, else None."""
    from gaia_core.cognition.agent_core import _wants_focus_transition
    force = os.getenv("GAIA_FORCE_THINKER", "").lower() in ("1", "true", "yes")
    if not (force or _wants_focus_transition(text_lower, source)):
        return None
    logger.info("[MODEL_SELECT] Focus requested — initiating FOCUSING transition")
    yield {"type": "token", "value": "[(i) FOCUSING mode requested — shifting Prime to GPU...]\n"}
    yield {"type": "flush"}
    outcome = yield from shift_to_focusing()
    if outcome == "focusing":
        return "prime"
    yield {"type": "token", "value": _FOCUS_FALLBACK[outcome]}
    yield {"type": "flush"}
    return None


def is_trivial(user_input: str, has_history: bool) -> bool:
    """A short greeting, status or simple factual question; never a follow-up."""
    low = user_input.lower()
    factual = any(p in low for p in _FACTUAL_PATTERNS)
    trivial = len(user_input) < 100 and (any(re.search(p, low) for p in _TRIVIAL_PHRASES) or factual)
    if trivial and has_history and any(sig in low for sig in _FOLLOWUP_SIGNALS):
        logger.info("[MODEL_SELECT] Follow-up reference detected with session history — "
                    "suppressing trivial classification")
        return False
    return trivial


def is_roleplay_invite(agent, user_input: str, knowledge_base_name) -> bool:
    """Regex first (common phrasings); then the embed stance classifier, which
    counts only inside a roleplay persona (one with a KB): in plain chat it
    fired on ordinary greetings and forced slow Prime escalation."""
    low = (user_input or "").lower()
    if any(re.search(p, low) for p in _ROLEPLAY_PATTERNS):
        return True
    try:
        embed = agent.model_pool.get_embed_model(timeout=0, lazy_load=True)
        if embed is None:
            return False
        cfg = agent.config.constants.get("EMBED_STANCE", {}) or {}
        if not cfg.get("enabled", True):
            return False
        from gaia_core.cognition.nlu.embed_stance_classifier import EmbedStanceClassifier
        clf = EmbedStanceClassifier.instance()
        if not clf.ready:
            clf.initialise(embed, config=cfg)
        if clf.ready:
            stance, score = clf.classify(user_input or "",
                                         confidence_threshold=float(cfg.get("confidence_threshold", 0.40)))
            if stance == "in_character_invitation" and knowledge_base_name:
                logger.info("[STANCE] embed classifier fired in_character_invitation (score=%.3f)", score)
                return True
    except Exception:
        logger.debug("[STANCE] embed classifier failed (non-fatal)", exc_info=True)
    return False


def _prime_reachable(agent) -> bool:
    """2026-05-15 (06z): forcing Prime with its container offline failed the
    turn (GAIA-CORE-078); check its health first and degrade to Core."""
    try:
        import httpx
        cfg = agent.config.MODEL_CONFIGS.get("prime", {}) or {}
        endpoint = cfg.get("endpoint") or os.environ.get("PRIME_ENDPOINT", "http://gaia-prime:7777")
        return httpx.get(f"{endpoint}/health", timeout=2.0).status_code == 200
    except Exception as e:
        logger.info(f"[MODEL_SELECT] Prime health check failed ({e}) — falling back to Core for this turn")
        return False


def escalate(agent, knowledge_base_name, trivial: bool, roleplay_invite: bool, gpu_sleeping: bool) -> Optional[str]:
    """A persona/KB or role-play turn goes to Prime when Prime holds the GPU.
    2026-11-17: the escalation was for the 4B Core; the 12B Core on the GPU
    follows a persona prompt, and Prime on the CPU took 61 s on the D&D one."""
    force = bool((knowledge_base_name and not trivial) or roleplay_invite)
    if force and gpu_sleeping:
        logger.info("[MODEL_SELECT] persona/kb turn stays with the mind on the GPU "
                    "(kb=%s, roleplay_invite=%s): Prime is on the CPU", knowledge_base_name, roleplay_invite)
        return None
    if not force:
        if knowledge_base_name and trivial:
            logger.info(f"[MODEL_SELECT] Knowledge base '{knowledge_base_name}' matched but query is trivial "
                        "— skipping prime override.")
        return None
    reason = "RAG-enabled persona" if knowledge_base_name else "explicit role-play invitation"
    logger.info(f"[MODEL_SELECT] {reason} — forcing escalation to Prime "
                f"(kb={knowledge_base_name}, roleplay_invite={roleplay_invite})")
    if "prime" not in agent.config.MODEL_CONFIGS:
        return None
    if _prime_reachable(agent):
        logger.info(f"[MODEL_SELECT] Overriding to 'prime' (reason: {reason}); "
                    f"engine will choose backend (gpu={not gpu_sleeping})")
        return "prime"
    logger.warning(f"[MODEL_SELECT] Prime unreachable; using Core for {reason} turn "
                   "(lower quality on long instruction stacks)")
    return "core" if "core" in agent.model_pool.models else None


def explicit_prime(model_pool, text_lower: str, gpu_sleeping: bool) -> Optional[str]:
    """A prime:/thinker: prefix outranks GAIA_BACKEND (which swallowed it)."""
    if not any(tag in text_lower for tag in _PRIME_PREFIXES):
        return None
    for cand in ("prime", "cpu_prime"):
        if cand == "prime" and gpu_sleeping:
            continue
        if cand in model_pool.models:
            logger.info("[MODEL_SELECT] Explicit prime: prefix → %s", cand)
            return cand
    return None


def _backend(agent) -> Optional[str]:
    # One reader for GAIA_BACKEND (s762): legacy names (gpu_prime) map to prime
    # here too, as they already did in Config.
    return gaia_backend(getattr(agent.config, "llm_backend", None))


def by_backend(agent, gpu_sleeping: bool) -> str:
    """GAIA_BACKEND / config.llm_backend; "auto" follows the gear: the mind on
    the GPU generates for the whole stretch, small talk included (Azrael,
    2026-11-03). Otherwise Core, then Prime, then cpu_prime."""
    pool = agent.model_pool
    backend = _backend(agent)
    if backend == "auto":
        backend = "prime" if not gpu_sleeping else "core"
        logger.info("[MODEL_SELECT] GAIA_BACKEND=auto resolved to '%s' (gear-follow)", backend)
    if backend:
        if backend == "prime" and gpu_sleeping:
            logger.info("GAIA_BACKEND='prime' but GPU is sleeping; falling back to default selection")
        elif backend in pool.models:
            return backend
        else:
            logger.info(f"Requested GAIA_BACKEND='{backend}' not present in model pool; "
                        "falling back to default selection")
    if "core" in pool.models:
        return "core"
    if "prime" in pool.models:
        return "prime"
    return "cpu_prime"


def available(agent, name: str, gpu_sleeping: bool) -> Optional[str]:
    """The chosen model lazily loaded, or the first fallback that loads, or None."""
    pool = agent.model_pool
    if name not in pool.models:
        logger.info(f"Selected model '{name}' not present in pool; attempting lazy load")
        try:
            pool.ensure_model_loaded(name)
        except Exception as e:
            log_gaia_error(logger, "GAIA-CORE-050", f"Lazy load failed for '{name}': {e}")
    if name in pool.models:
        return name
    logger.info(f"Model '{name}' still not available after lazy load; attempting fallback selection "
                f"(pool: {list(pool.models.keys())})")
    backend = _backend(agent)
    candidates = []
    if backend and not (backend == "prime" and gpu_sleeping):
        candidates.append(backend)
    candidates.extend(["core", "prime", "cpu_prime", "oracle", "azrael"])
    for cand in candidates:
        if cand == "prime" and gpu_sleeping:
            continue
        if cand not in pool.models:
            try:
                pool.ensure_model_loaded(cand)
            except Exception as e:
                logger.warning(f"Lazy load failed for '{cand}': {e}")
        if cand in pool.models:
            logger.info(f"Fallback selected model: {cand}")
            return cand
    return None


def choose(agent, user_input: str, session_id: str, knowledge_base_name, source, pinned: Optional[str]):
    """Generator (focus progress tokens); returns the model name, or None if none is available."""
    gpu_sleeping = not agent._is_prime_available
    text_lower = user_input.lower()
    name = pinned
    focused = yield from focus(text_lower, source)
    name = focused or name
    trivial = is_trivial(user_input, bool(agent.session_manager.get_history(session_id)))
    invite = is_roleplay_invite(agent, user_input, knowledge_base_name)
    if not name:
        name = escalate(agent, knowledge_base_name, trivial, invite, gpu_sleeping)
    if not name:
        name = explicit_prime(agent.model_pool, text_lower, gpu_sleeping)
    if not name:
        name = by_backend(agent, gpu_sleeping)
    return available(agent, name, gpu_sleeping)
