"""Goal detection: identify the overarching user goal.

Only THINKER turns run it; REFLEX and OPERATOR skip it. The result goes on
packet.goal_state.
"""
import logging

from gaia_common.utils.thoughtstream import write as ts_write

logger = logging.getLogger("GAIA.AgentCore")


def detect(agent, packet, pipeline_depth: str, session_id: str, source, metadata,
           detector=None, inference=None) -> None:
    if pipeline_depth != "THINKER":
        return
    try:
        from gaia_core.cognition.goal_detector import GoalDetector
        goal_detector = detector or GoalDetector(config=agent.config)
        packet.goal_state = goal_detector.detect(
            packet=packet,
            session_manager=agent.session_manager,
            session_id=session_id,
            model_pool=agent.model_pool,
            inference=inference,
            infer_now=inference is not None,
        )
        if packet.goal_state and packet.goal_state.current_goal:
            ts_write({
                "type": "goal_detect",
                "goal": packet.goal_state.current_goal.goal_id,
                "confidence": packet.goal_state.current_goal.confidence.value,
                "source": packet.goal_state.current_goal.source,
            }, session_id, source=source, destination_context=metadata)
    except Exception:
        logger.debug("Goal detection failed (non-fatal)", exc_info=True)


def start(agent, packet, session_id: str, pipeline_depth: str, *, intent_reading, early_intent):
    """(detector, inference): rdq1.7, the goal is inferred in the background
    beside RAG, intent detection and retrieval, on whichever mind holds the
    GPU (on the CPU it took the cores embeddings need); with both minds on
    the CPU the goal carries over. THINKER only."""
    if pipeline_depth != "THINKER":
        return None, None
    detector = inference = None
    try:
        from gaia_core.cognition.agent_core import _gpu_role
        from gaia_core.cognition.goal_detector import GoalDetector
        role = _gpu_role()
        detector = GoalDetector(config=agent.config)
        if role:
            # d3px.5: her reading as the hint; the embedding's estimate without one.
            minds = intent_reading.minds if intent_reading is not None else None
            hint = f"{minds['act']} ({minds['depth']})" if minds and minds.get("act") else early_intent
            inference = detector.start_inference(packet, agent.session_manager, session_id, agent.model_pool,
                                                 intent=hint, role=role)
    except Exception:
        logger.debug("Goal inference could not start (non-fatal)", exc_info=True)
    return detector, inference
