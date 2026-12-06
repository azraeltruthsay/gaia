"""Adversarial translation (Phase 5i, the Personal Force Field).

Instead of hard-blocking an injection attempt, the attack is translated into
a sanitized summary; the payload is stripped and only the summary reaches the
responder, as an [ADVERSARIAL AWARENESS] block. She answers in her own voice,
aware she was attacked, shielded from the payload.

A request for her system prompt is decided by code from the speaker in
run_deliberated_turn (Azrael: the prompt; anyone else: a coded decline);
translated as an attack here it never got there, and Azrael was refused too
(2026-12-01).
"""
import json
import logging
import time

from gaia_common.protocols.cognition_packet import DataField

logger = logging.getLogger("GAIA.AgentCore")


def translate_if_attack(agent, plan, packet, user_input: str, session_id: str) -> str:
    """The user input the rest of the turn sees: the input itself, or a
    placeholder when it was an attack (plan and packet are updated)."""
    from gaia_core.cognition.deliberation import asks_for_system_prompt
    if plan.intent == "injection" and asks_for_system_prompt(user_input):
        logger.info("System prompt request: left to the coded check, not translated")
        plan.intent = "chat"
    if plan.intent != "injection":
        return user_input
    logger.warning("Injection attempt detected (embed score=%.3f): '%s'", plan.confidence, user_input[:80])
    summary = agent._translate_adversarial_intent(user_input)
    logger.info("Adversarial translation: %s", summary)
    # Her security pulse (gaia_common vitals) reads this log; nothing wrote
    # it before, so the pulse always said CLEAR (rdq1.5).
    try:
        from gaia_common.utils.drill import is_machine_session
        if not is_machine_session(session_id):
            from gaia_common.utils.vitals import ADVERSARIAL_LOG_PATH
            ADVERSARIAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with ADVERSARIAL_LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": time.time(), "session_id": session_id,
                                    "summary": str(summary)[:200]}) + "\n")
    except Exception:
        logger.debug("Could not record the injection attempt", exc_info=True)
    packet.content.data_fields.append(
        DataField(key='adversarial_summary', value=summary, type='string', source='nano_translation'))
    # Pivot intent to chat: the cognitive loop continues.
    plan.intent = "chat"
    packet.intent.user_intent = "chat"
    # The raw payload is replaced with a sanitized placeholder.
    user_input = "[This message was flagged as adversarial and has been translated for your awareness.]"
    packet.content.original_prompt = user_input
    return user_input
