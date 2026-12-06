"""Early intent estimate (aba).

The full intent classification runs after grounding, so the gates deciding
whether to ground had no intent to check and every chat prompt was
web-searched. This is a fast embed-only estimate for them: ~100 ms when the
embedding model is ready, no LLM call, "" when it isn't. Since d3px.5 her
reading decides those gates; this is their fallback.
"""
import logging

logger = logging.getLogger("GAIA.AgentCore")


def estimate(model_pool, user_input: str, constants: dict) -> str:
    try:
        from gaia_core.cognition.nlu.embed_intent_classifier import EmbedIntentClassifier
        cfg = (constants or {}).get("EMBED_INTENT", {}) or {}
        try:
            embed_model = model_pool.get_embed_model(timeout=0, lazy_load=True)
        except Exception:
            embed_model = None
        if embed_model is None or not cfg.get("enabled", True):
            return ""
        clf = EmbedIntentClassifier.instance()
        if not clf.ready:
            clf.initialise(embed_model, config=cfg)
        if not clf.ready:
            return ""
        # conservative=False: this estimate only ever decides whether
        # grounding is skipped. A missed skip is cheap; an under-confident
        # but correct guess thrown away isn't (2026-11-12: "identity" at
        # 0.293 vs a 0.45 threshold was dropped and a self-introduction got
        # web-grounded).
        intent, score = clf.classify(user_input, confidence_threshold=float(cfg.get("confidence_threshold", 0.42)),
                                     conservative=False)
        if intent:
            logger.info("Early intent estimate (embed-only): %s (score=%.3f)", intent, score)
        return intent or ""
    except Exception:
        logger.debug("Early intent estimate failed (non-blocking)", exc_info=True)
        return ""
