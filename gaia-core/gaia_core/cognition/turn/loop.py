"""The session's loop-recovery manager for this turn. A recovery context left
by a reset goes into the prompt (prompt_builder reads it); this only notes it."""
import logging

logger = logging.getLogger("GAIA.AgentCore")


def manager(session_id: str, constants: dict):
    """The configured manager, or None when it can't be set up."""
    from gaia_core.cognition.loop_recovery import build_loop_detection_config_from_constants, get_recovery_manager
    try:
        mgr = get_recovery_manager(session_id)
        mgr.config = build_loop_detection_config_from_constants(constants)
        mgr.enabled = constants.get("LOOP_DETECTION_ENABLED", True)
    except Exception:
        logger.debug("Loop detection initialization failed, continuing without", exc_info=True)
        return None
    try:
        if mgr.get_recovery_context():
            logger.info("Loop recovery context pending, will inject into prompt")
    except Exception:
        logger.debug("Failed to get loop recovery context", exc_info=True)
    return mgr
