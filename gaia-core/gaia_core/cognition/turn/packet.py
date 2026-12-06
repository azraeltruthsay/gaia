"""The turn's cognition packet: created from the reviewed history, then seeded
with what the stages before it found (letters worked out, her founding
documents for a question about herself, the probe, early intent, her reading,
stakes)."""
import logging

from gaia_common.protocols.cognition_packet import DataField
from gaia_core.cognition import outcome_ledger
from gaia_core.cognition.history_review import review_history

logger = logging.getLogger("GAIA.AgentCore")


def create(agent, user_input: str, session_id: str, selected_model_name: str, *,
           source, destination, metadata, attachments, user_msg_persisted: bool):
    """(packet, history). Records the user's message if no earlier path did."""
    history = agent.session_manager.get_history(session_id).copy()
    # Pre-injection history review: check for epistemic violations
    try:
        hr_cfg = agent.config.constants.get("HISTORY_REVIEW", {})
        history = review_history(history, config=hr_cfg, session_id=session_id)
    except Exception:
        logger.warning("AgentCore: history review failed, using raw history", exc_info=True)

    packet = agent._create_initial_packet(
        user_input, session_id, history, selected_model_name,
        source=source, destination=destination, metadata=metadata,
        attachments=attachments,
    )
    # Outcome ledger (gjuh.2): this turn's id, so every record of the turn
    # (main.py's inline tool calls too) and a later pushback on it share one packet_id.
    outcome_ledger.note_turn(session_id, packet.header.packet_id)
    if not user_msg_persisted:
        agent.session_manager.add_message(session_id, "user", user_input)
        agent._emit_timeline_message(session_id, "user", source)
        # 2026-11-17: warmth or hostility moves where she stands with them.
        try:
            from gaia_core.cognition.regard_signals import note_regard
            note_regard(session_id, metadata, user_input)
        except Exception:
            logger.debug("regard signal failed", exc_info=True)
    return packet, history


def self_grounding(agent, packet, user_input: str, intent_reading) -> None:
    """d3px: a question about herself is answered from her founding documents,
    her constitution first (Azrael, 2026-11-27). Both minds read it as answered
    from her memory; the read began at the start of the turn (~0.3 s)."""
    try:
        from gaia_core.cognition import self_grounding as sg
        if intent_reading is not None and sg.enabled():
            minds = intent_reading.wait_minds(timeout=1.5)
            if sg.wanted(minds):
                embed = agent.model_pool.get_embed_model(timeout=0, lazy_load=True)
                note = sg.note_for(user_input or "", embed) if embed is not None else ""
                if note:
                    packet.content.data_fields.append(DataField(
                        key='self_grounding', value=note, type='string', source='founding_docs'))
                    logger.info("[SELF] answered from her founding documents (%d chars)", len(note))
    except Exception:
        logger.debug("self-grounding failed (non-fatal)", exc_info=True)


def reading_of(minds) -> dict:
    """The turn's one reading as the packet carries it (d3px.5): the combined
    axes, what every mind read on each axis, and the least sure of them."""
    reading = {k: minds.get(k) for k in ("act", "sources", "depth", "agreed", "minds")}
    reading["each"] = {ax: [r[ax][0] for r in minds.get("readings") or []]
                       for ax in ("act", "source", "depth")}
    reading["conf"] = {ax: round(min(float(r[ax][1]) for r in minds["readings"]), 3)
                       for ax in ("act", "source", "depth") if minds.get("readings")}
    return reading


def seed(agent, packet, user_input: str, *, letter_working, probe_result, early_intent,
         intent_reading, stakes_result) -> None:
    """What the stages before the packet found (o9dh/saq3: they ran before it existed)."""
    fields = packet.content.data_fields
    if letter_working:
        fields.append(DataField(key='letter_working', value=letter_working, type='string',
                                source='letter_count'))
    self_grounding(agent, packet, user_input, intent_reading)
    if probe_result and probe_result.has_hits:
        fields.append(DataField(key='semantic_probe_result', value=probe_result.to_dict(),
                                type='json', source='semantic_probe'))
    if early_intent:
        try:
            packet.intent.user_intent = early_intent
        except Exception:
            logger.debug("early intent attach to packet failed", exc_info=True)
    # For what reads the packet (the prompt builder, deliberation, the
    # Observer). Stage 0 already waited for it; no further wait here.
    try:
        minds = intent_reading.minds if intent_reading is not None else None
        if minds:
            packet.intent.reading = reading_of(minds)
    except Exception:
        logger.debug("reading attach to packet failed", exc_info=True)
    if stakes_result is not None:
        try:
            fields.append(DataField(key="stakes_classification", value=stakes_result.to_dict(),
                                    type="json", source="stakes_classifier_6ho"))
        except Exception:
            logger.debug("stakes_classification attach failed", exc_info=True)
