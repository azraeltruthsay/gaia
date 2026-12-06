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
