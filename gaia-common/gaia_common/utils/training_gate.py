"""Whether GAIA may start training on her own (sleep tasks, the code-skill
loop; the observer scorer that also did was retired in rdq1).

Retired for now (Azrael, 2026-12-01): since Prime became Qwen3-VL the
trainer couldn't load it, and every automatic run failed and (until
d46f00e) reported a fake success with an empty adapter. Her own study tool
(manage/study via gaia-mcp) is a separate, asked-for action and is not
gated here. Turn back on with AUTO_TRAINING.enabled in gaia_constants.json.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("GAIA.TrainingGate")


def auto_training_enabled(what: str = "") -> bool:
    try:
        from gaia_common.config import Config
        cfg = (Config.get_instance().constants or {}).get("AUTO_TRAINING") or {}
    except Exception:
        cfg = {}
    on = bool(cfg.get("enabled", False))
    if not on:
        logger.info("Automatic training is retired; not starting %s", what or "a run")
    return on
