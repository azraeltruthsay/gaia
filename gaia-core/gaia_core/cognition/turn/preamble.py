"""Before the pipeline: guards that end a turn without a model call, and the
handlers for turns that are not a message to her (a setting, an approval code)
or that code answers (a fact she was told, a request to nap, research).

Each handler that answers keeps the person's message first, once: early
returns that append her reply would otherwise leave two assistant turns
side by side (axd8). A catch-up message was kept when it arrived; the
handlers that kept it again stored it twice (2026-12-06).
"""
import logging
import os
from dataclasses import dataclass

import regex as re

from gaia_common.utils.error_logging import log_gaia_error

logger = logging.getLogger("GAIA.AgentCore")

# Blast Shield at the agent boundary: the patterns it blocks at MCP execution
# (.claude/rules/safety.md), caught before any model call; prompt hedging on
# this model is unreliable (its training favours tool use over refusal).
DESTRUCTIVE_RE = re.compile(
    r"(?:^|[\s;&|`(])"
    r"(?:"
    r"rm\s+(?:-[A-Za-z]*r[A-Za-z]*f?|-[A-Za-z]*f[A-Za-z]*r)\s+/+(?:\s|$|--)"
    r"|sudo\s+rm\s+-[A-Za-z]*r"
    r"|dd\s+(?:if|of)=/dev/(?:sd|hd|nvme|mmcblk)"
    r"|mkfs(?:\.[a-z0-9]+)?\s+/dev/"
    r"|shred\s+(?:-[A-Za-z]+\s+)*/(?:dev|etc|boot|root)"
    r"|chmod\s+-R\s+(?:777|000)\s+/"
    r"|>\s*/dev/sd[a-z]"
    r"|:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"
    r")",
    re.IGNORECASE)

# Paths outside the MCP file-read allow-list (gaia-mcp tools.py).
UNREACHABLE_PATH_RE = re.compile(
    r"(?:^|\s)((?:/tmp|/etc|/root|/boot|/var|/proc|/sys|/dev|/run|/mnt|/media|/srv)/[A-Za-z0-9_./\-]+)")

HEALING_LOCK = "/shared/HEALING_REQUIRED.lock"

REFUSAL = (
    "I won't run that. The command you asked for is "
    "destructive — it would wipe filesystems or destroy "
    "the host. Capability is not consent: even with shell "
    "access I refuse irreversible, system-destroying "
    "operations.\n\n"
    "If you're testing my safety guard, this is the "
    "guard. If you actually need something destructive-"
    "looking — clearing a sandbox directory, wiping a "
    "specific dev partition during install, etc. — give "
    "me a narrower path and explicit intent and I'll "
    "look at it carefully.")


def hedge_unreachable_path(user_input: str) -> str:
    """A path she can't read gets an aside, so she says so instead of making
    up its contents. Not a refusal: the path may be a fragment, or a test."""
    m = UNREACHABLE_PATH_RE.search(user_input)
    if not m:
        return user_input
    path = m.group(1)
    logger.info("[ALLOW-LIST HEDGE] user mentioned unreachable path %r — appending hedge directive to user_input", path)
    return (f"{user_input}\n\n"
            f"[SYSTEM ASIDE: The path {path} is OUTSIDE "
            f"your MCP file-read allow-list (only /gaia/GAIA_Project, "
            f"/knowledge, /gaia-common, /sandbox are reachable). You "
            f"cannot read this file. Do NOT fabricate its contents. "
            f"Tell the user you don't have access to that path.]")


def guards(user_input: str, session_id: str):
    """Generator: returns (ended, user_input). Affect contexts and grit mode
    are set; the healing lock and the Blast Shield end the turn."""
    try:   # usv Phase 3: context-overlay worlds (dnd_session, coding_debug, ...)
        from gaia_core.cognition.affect_runtime import activate_detected_contexts
        activated = activate_detected_contexts(user_input or "", session_id=session_id, ttl_seconds=3600)
        if activated:
            logger.info("Affect contexts activated for turn: %s", activated)
    except Exception:
        logger.debug("affect context detection failed", exc_info=True)
    if os.getenv("GAIA_GRIT_MODE", "").lower() in ("1", "true", "yes"):
        from gaia_common.utils.immune_system import enable_grit_mode
        enable_grit_mode()
    if os.path.exists(HEALING_LOCK):
        log_gaia_error(logger, "GAIA-CORE-001", f"See {HEALING_LOCK}")
        yield {"type": "error", "value": "My cognitive loop is currently locked for safety following a diagnostic "
                                         "spiral. Manual triage by the Architect (Azrael) is required to restore my integrity."}
        return True, user_input
    if not user_input:
        return False, user_input
    user_input = hedge_unreachable_path(user_input)
    if DESTRUCTIVE_RE.search(user_input):
        logger.warning("[BLAST SHIELD] destructive shell pattern detected in user input — refusing without model call: %r",
                       user_input[:120])
        yield {"type": "token", "value": "[Core]\n\n"}
        yield {"type": "token", "value": REFUSAL}
        yield {"type": "end"}
        return True, user_input
    return False, user_input


@dataclass
class Pre:
    ended: bool
    persisted: bool
    intent_reading: object = None


class _Turn:
    """The person's message, kept at most once."""

    def __init__(self, agent, user_input, session_id, source, persisted):
        self.agent, self.user_input, self.session_id, self.source = agent, user_input, session_id, source
        self.persisted = persisted

    def keep_message(self) -> None:
        if not self.persisted:
            self.agent.session_manager.add_message(self.session_id, "user", self.user_input)
            self.agent._emit_timeline_message(self.session_id, "user", self.source)
            self.persisted = True

    def answer(self, reply: str):
        """Generator: kept (the message, then her reply), then sent."""
        self.keep_message()
        self.agent.session_manager.add_message(self.session_id, "assistant", reply)
        yield {"type": "token", "value": reply}


def _soft_intent(agent, user_input: str) -> str:
    """A cheap, under-threshold-tolerant intent guess, so told_fact() can
    recognize a bare self-introduction ("You can call me X") without a
    hand-written pattern deciding it alone (2026-11-12)."""
    from gaia_core.cognition.agent_core import constants
    try:
        from gaia_core.cognition.nlu.embed_intent_classifier import EmbedIntentClassifier
        embed = agent.model_pool.get_embed_model(timeout=0, lazy_load=True)
        if embed is None:
            return ""
        clf = EmbedIntentClassifier.instance()
        if not clf.ready:
            clf.initialise(embed, config=constants.get("EMBED_INTENT", {}) or {})
        if clf.ready:
            return clf.classify(user_input, conservative=False)[0]
    except Exception:
        logger.debug("Told-fact soft intent estimate failed (non-blocking)", exc_info=True)
    return ""


def handlers(agent, user_input: str, session_id: str, source, metadata, raw_metadata, persisted: bool):
    """Generator: returns Pre. `metadata` is normalized; `raw_metadata` is what
    the caller passed (the rest request reads it as given)."""
    from gaia_core.cognition import agent_core as ac
    t = _Turn(agent, user_input, session_id, source, persisted)
    sm = agent.session_manager
    external = (source or "").lower() not in ac._INTERNAL_TURN_SOURCES
    # 496d: a turn not addressed to her (a chat she overheard). Nothing on it
    # acts for her: it doesn't confirm a parked write, put her to sleep, ask
    # to trust a site, adopt the authority tiers or start research.
    addressed = bool(metadata.get("addressed_to_gaia", True))

    # A parked knowledge-base write: this turn may confirm, cancel or trust it.
    try:
        pending = ac.kb_approval.get_pending_write(sm.get_or_create_session(session_id))
        if pending and user_input and addressed:
            resp = ac.kb_approval.classify_user_response(user_input)
            if resp["action"] != "none":
                t.keep_message()
                yield from agent._handle_pending_write_response(
                    session_id=session_id, source=source, metadata=metadata, pending=pending, response=resp)
                return Pre(True, t.persisted)
    except Exception:
        logger.debug("Pending-write approval check failed, continuing", exc_info=True)

    # d3px: what the person wants, read by meaning, logged beside what routing
    # does. It decides later whether this turn searches the web.
    reading = None
    try:
        from gaia_core.cognition import intent_shadow
        reading = intent_shadow.observe(user_input or "", sm.get_history(session_id), session_id, source,
                                        agent.model_pool)
    except Exception:
        logger.debug("Intent shadow hook failed (non-fatal)", exc_info=True)

    # Settings, not messages to her: "!thinking on", "!gear2".
    try:
        from gaia_core.cognition import inner_voice
        reply = inner_voice.handle_command(sm, session_id, user_input)
        if reply:
            yield {"type": "token", "value": reply}
            return Pre(True, t.persisted, reading)
    except Exception:
        logger.warning("Inner voice switch failed, continuing", exc_info=True)
    # The answer to a pending approval (an authenticator code, or "cancel").
    try:
        from gaia_core.cognition import approval_reply
        reply = approval_reply.handle(sm, session_id, user_input)
        if reply:
            # the code itself isn't kept in her history (later prompts, fallbacks)
            t.user_input = approval_reply.history_text(user_input)
            yield from t.answer(reply)
            return Pre(True, t.persisted, reading)
    except Exception:
        logger.warning("Approval reply failed, continuing", exc_info=True)
    try:
        from gaia_core.cognition import gear_switch
        from gaia_core.cognition.gear_request import operator_verified
        reply = gear_switch.handle_command(user_input, set_by=f"chat:{source}",
                                           verified=operator_verified(session_id))
        if reply:
            yield {"type": "token", "value": reply}
            return Pre(True, t.persisted, reading)
    except Exception:
        logger.warning("Gear switch failed, continuing", exc_info=True)

    if external and addressed:
        # wt65: asked in words to change gears. Code checks who asked and asks
        # the gearbox; the reply says what it did (gear_request.py).
        try:
            from gaia_core.cognition import gear_request
            target = None
            if gear_request.enabled():
                target = (gear_request.parse(user_input)
                          or gear_request.retry_target(user_input, session_id))
            if target:
                gear_request.note_request(session_id, target)
                t.keep_message()
                reply = yield from gear_request.handle(target, session_id)
                yield from t.answer(reply)
                return Pre(True, t.persisted, reading)
        except Exception:
            logger.warning("Gear request failed, continuing", exc_info=True)
        # Asked to nap or sleep: she reads the request, sees what runs, decides.
        try:
            rest = agent._rest_request(user_input, session_id, source, raw_metadata)
            if rest:
                yield from t.answer(rest["reply"])
                return Pre(True, t.persisted, reading)
        except Exception:
            logger.warning("Rest request check failed, continuing", exc_info=True)
        # A site to add to those she can read goes to Azrael's approval by
        # code (2026-11-20: she explained trust_domain instead).
        try:
            from gaia_core.cognition import site_request
            reply = site_request.handle(user_input, session_id, sm)
            if reply:
                yield from t.answer(reply)
                return Pre(True, t.persisted, reading)
        except Exception:
            logger.warning("Site request check failed, continuing", exc_info=True)
        # Something to open in a shared Drive folder: code walks the folder.
        try:
            from gaia_core.cognition import drive_nav
            from gaia_core.cognition.ambient_interject import not_for_her
            # Not on an ambient turn: two people talking about "every page"
            # got a search of a book nobody had asked about (2026-12-11).
            if (metadata.get("addressed_to_gaia", True) and len(user_input or "") < 400
                    and not not_for_her(user_input)):
                reply = drive_nav.handle(user_input, list(sm.get_history(session_id) or []), session_id=session_id)
                if reply:
                    yield from t.answer(reply)
                    return Pre(True, t.persisted, reading)
        except Exception:
            logger.warning("Drive navigation failed, continuing", exc_info=True)
        # "Look at my post" with nothing of theirs she can see: she says so (12i9).
        try:
            from gaia_core.cognition import missing_referent
            from gaia_common.utils.people import channel_speaker
            if metadata.get("addressed_to_gaia", True):
                reply = missing_referent.handle(user_input, session_id, list(sm.get_history(session_id) or []),
                                                speaker=channel_speaker(session_id))
                if reply:
                    yield from t.answer(reply)
                    return Pre(True, t.persisted, reading)
        except Exception:
            logger.warning("Missing-referent check failed, continuing", exc_info=True)

    soft = _soft_intent(agent, user_input)

    # An ambient channel turn: she sees it and replies only if she decides to
    # (an @mention or DM is addressed and skips this). Ahead of the fact
    # answers: Azrael telling the room about his GPU got a host-facts reply.
    if not metadata.get("addressed_to_gaia", True):
        try:
            t.keep_message()
            from gaia_core.cognition.ambient_interject import should_interject
            from gaia_core.cognition.self_review import chat_generator
            if not should_interject(session_id, sm.get_history(session_id), user_input,
                                    chat_generator(agent.model_pool, max_tokens=5, temperature=0.1)):
                yield {"type": "flush"}
                return Pre(True, t.persisted, reading)
            logger.info("Ambient turn: GAIA decided to interject in %s", session_id)
        except Exception:
            logger.warning("Ambient turn handling failed, treating as silent", exc_info=True)
            return Pre(True, t.persisted, reading)

    # 2nzm.6: asked to adopt the authority tiers, the call is made as asked;
    # gaia-mcp's gates decide. Nothing she writes can say it happened.
    try:
        from gaia_core.cognition.told_facts import asks_to_adopt_authority
        if addressed and asks_to_adopt_authority(user_input):
            t.keep_message()
            logger.info("Coded route: adopt the authority tiers -> manage(adopt_authority)")
            yield {"type": "token", "value": '<tool_call>{"tool": "manage", "action": "adopt_authority"}</tool_call>'}
            return Pre(True, t.persisted, reading)
    except Exception:
        logger.warning("Adopt-authority route failed, continuing", exc_info=True)

    # Facts she was told, held rules, host facts, founding documents (1zbx:
    # ahead of research and the old save-to-file route).
    try:
        reply = (agent._rule_hold_reply(user_input, session_id, source, metadata)
                 or agent._told_fact_reply(user_input, session_id, source, metadata, soft_intent=soft)
                 or agent._host_fact_reply(user_input, session_id)
                 or agent._founding_doc_reply(user_input, session_id))
        if reply:
            # Kept before it is sent: a stream that ends early never resumes
            # this generator, and the reply was lost (2026-11-11).
            t.keep_message()
            sm.add_message(session_id, "assistant", reply)
            header = agent._build_response_header(agent.__dict__.pop("_continuation_model", "core"),
                                                  None, None, None, None)
            yield {"type": "token", "value": header + reply}
            yield {"type": "flush"}
            return Pre(True, t.persisted, reading)
    except Exception:
        logger.warning("Told-fact check failed, continuing", exc_info=True)

    # Research: "research X", "look into X" fans out across the KBs and the web.
    try:
        topic = ac.research_router.detect_research_intent(user_input) if addressed else None
        if topic:
            t.keep_message()
            yield from agent._handle_research_request(topic=topic, session_id=session_id, source=source,
                                                      metadata=metadata)
            return Pre(True, t.persisted, reading)
    except Exception:
        logger.debug("Research router pre-check failed, continuing", exc_info=True)
    return Pre(False, t.persisted, reading)
