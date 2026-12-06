"""Intent detection: the label plan, then the local-fact shortcut.

d3px.5: with her reading in hand, the label's Core call (its last stage, on
694 of 847 messages held out) is skipped: it changed 123 labels and the gates
still reading a label barely moved (probe grounding needless 38 vs 44 of 686,
self-questions 17 vs 13 of 80), for ~0.3 s a turn on the GPU and ~10 s on the
CPU (gear 2). Without a reading the label is the fallback, so it keeps the call.
"""
import logging
from typing import Optional, Tuple

import gaia_core.utils.gaia_rescue_helper as rescue_helper
from gaia_common.protocols.cognition_packet import DataField, PacketState
from gaia_common.utils.thoughtstream import write as ts_write
from gaia_core.cognition.nlu.intent_detection import detect_intent

logger = logging.getLogger("GAIA.AgentCore")


def probe_context(probe_result) -> str:
    """A short hint for the intent detector from the semantic probe's hits."""
    if not (probe_result and probe_result.has_hits):
        return ""
    unique_phrases = list(dict.fromkeys(h.phrase for h in probe_result.hits[:5]))
    return (f"User references {probe_result.primary_collection} entities "
            f"({', '.join(unique_phrases)})")


def recite_target(agent, user_input: str, session_id: str) -> Optional[str]:
    """'Recite that poem': the work it points back at, so recitation fetches it."""
    try:
        from gaia_core.cognition import recite_referent
        text = recite_referent.resolve(user_input, agent.session_manager.get_history(session_id))
        if text:
            agent.logger.info("Recite request points back: '%s' -> '%s'", user_input[:60], text)
        return text
    except Exception:
        agent.logger.debug("recite referent lookup failed (non-fatal)", exc_info=True)
        return None


def label(agent, user_input: str, session_id: str, probe_result, selected_model,
          intent_reading) -> Tuple[object, Optional[str]]:
    """(plan, recite_text). Core labels only when her reading is missing."""
    pool = agent.model_pool
    lite_llm = None
    reading = intent_reading.wait_minds(timeout=1.0) if intent_reading is not None else None
    try:
        # Lazy-load core model on demand (GAIA_AUTOLOAD_MODELS may be 0)
        if reading is None and pool.ensure_model_loaded("core"):
            lite_llm = pool.models.get("core")
        if lite_llm:
            pool.set_status("core", "busy")
    except Exception:
        lite_llm = None

    # Grab the embedding model for intent classification (non-blocking)
    embed_model = None
    try:
        embed_model = pool.get_embed_model(timeout=0, lazy_load=True)
    except Exception as exc:
        logger.debug("AgentCore: embed model lazy load failed (non-fatal): %s", exc)

    recite_text = recite_target(agent, user_input, session_id)

    try:
        plan = detect_intent(
            recite_text or user_input,
            agent.config,
            lite_llm=lite_llm,
            full_llm=None,  # never Prime for intent detection
            fallback_llm=lite_llm or selected_model,
            probe_context=probe_context(probe_result),
            embed_model=embed_model,
        )
    finally:
        try:
            if lite_llm:
                pool.release_model_for_role("core")
            pool.release_model_for_role("prime")
        except Exception:
            agent.logger.debug("AgentCore: release_model_for_role failed during intent-detect cleanup",
                               exc_info=True)
    return plan, recite_text


def local_fact(agent, user_input: str, session_id: str):
    """Generator: a stored fact for this exact question answers at once; returns True if sent."""
    try:
        fact = rescue_helper.recall_fact(key=user_input, limit=1)
    except Exception:
        fact = ""
    if fact and not fact.strip().startswith("🧠 Memory store is empty"):
        # Recorded before it is sent (see the founding-documents reply).
        agent.session_manager.add_message(session_id, "assistant", fact)
        yield {"type": "token", "value": fact}
        return True
    return False


def stamp(packet, plan, session_id: str, source, metadata) -> None:
    packet.intent.user_intent = plan.intent
    packet.intent.confidence = 0.9  # Placeholder
    packet.status.state = PacketState.PROCESSING
    packet.content.data_fields.append(DataField(key='read_only_intent', value=plan.read_only, type='boolean'))
    ts_write({"type": "intent_detect", "intent": plan.intent, "read_only": plan.read_only},
             session_id, source=source, destination_context=metadata)
