"""
Memento Skill: System Pulse (Phase 5i — Sovereign Awareness)

GAIA reads her own vitals across four pulse domains (biological,
structural, cognitive, security) and gets one Sovereign Status. The
readers live in gaia_common.utils.vitals (GaiaVitals), the one copy.
This skill used to keep a second, inline copy as a fallback; it read
two gaia-core routes that never existed (rdq1.5/rdq1.6), so it was
retired.

Usage (via MCP SkillManager):
    result = await skill_manager.execute_limb("system_pulse", {})
"""

import logging
from typing import Any, Dict

logger = logging.getLogger("GAIA.Skill.SystemPulse")


def execute(params: Dict[str, Any] = None) -> Dict[str, Any]:
    """Execute the System Pulse skill.

    Delegates to GaiaVitals (Phase 5-C unified vitals manager).

    Args:
        params: Optional dict. Supports:
            - verbose (bool): Include full pulse details (default True)

    Returns:
        Dict with sovereign_status, irritation_score, and pulse data.
    """
    params = params or {}
    try:
        from gaia_common.utils.vitals import GaiaVitals
        report = GaiaVitals().get_sovereign_health(verbose=params.get("verbose", True))
        report["ok"] = True
        return report
    except Exception as e:
        logger.warning("System pulse failed", exc_info=True)
        return {"ok": False, "error": f"could not read vitals: {e}"}
