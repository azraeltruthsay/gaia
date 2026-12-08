"""
Initiative Engine: one autonomous cycle of looking into something nobody asked about.

Called by SleepTaskScheduler (initiative_cycle, in sleep) and by
SleepCycleLoop (active idle). Code finds the topics in her system digest and
she judges the top one (initiative_review, gjuh.9). It used to hand her a
self-prompt naming add_topic / resolve_topic / write_file, tools she doesn't
have, over a topic cache nothing ever filled (eikr).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("GAIA.InitiativeEngine")


class InitiativeEngine:
    """Runs one initiative review over the topics code found."""

    def __init__(self, config, agent_core=None) -> None:
        self.config = config
        self.agent_core = agent_core

    def execute_turn(self) -> Optional[Dict[str, Any]]:
        """Review the top topic. Returns {"topic_id", "status"} when one was
        reviewed, None when there was nothing to look into."""
        pool = getattr(self.agent_core, "model_pool", None)
        if pool is None:
            logger.warning("InitiativeEngine: no model pool, skipping turn")
            return None
        from gaia_core.cognition import initiative_review
        from gaia_core.cognition.self_review import chat_generator
        try:
            # chat_generator never wakes her; Prime first, then Core.
            result = initiative_review.run(chat_generator(pool, max_tokens=300, temperature=0.2))
        except Exception:
            logger.error("InitiativeEngine: review failed", exc_info=True)
            return {"topic_id": None, "status": "error"}
        if not result or not result.get("reviewed"):
            logger.info("InitiativeEngine: nothing to look into (%s)",
                        (result or {}).get("refresh", "no digest"))
            return None
        done = result["reviewed"][0]
        logger.info("InitiativeEngine: %s -> %s", done["topic_id"], done["outcome"])
        return {"topic_id": done["topic_id"], "status": done["outcome"]}
