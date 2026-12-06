"""Stakes classification (6ho Phase 2).

Multi-axis disambiguation before the persona overlay: is the utterance a
real-world urgency, in-game, or AMBIGUOUS (the load-bearing case: "I broke
my leg" during a D&D session). It classifies and logs; the result is
attached to the packet once the packet exists (o9dh/saq3: attaching it here,
before the packet was made, failed silently on every call).
"""
import logging

logger = logging.getLogger("GAIA.AgentCore")


def classify(user_input: str):
    """The stakes result, or None if classification failed."""
    try:
        from gaia_core.cognition.stakes_classifier import (
            STAKES_NONE, classify_stakes, is_role_play_active)
        result = classify_stakes(user_input or "", role_play_active=is_role_play_active())
        if result.stakes != STAKES_NONE:
            logger.info(
                "Stakes: %s (id=%s, body=%s, clarify=%s, conf=%.2f, safety=%s, game=%s)",
                result.stakes, result.identity, result.proprioceptive,
                result.requires_clarification, result.confidence,
                result.matched_safety[:3], result.matched_game[:3])
        return result
    except Exception:
        logger.debug("Stakes classification failed", exc_info=True)
        return None
