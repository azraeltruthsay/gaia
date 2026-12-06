"""Pipeline depth: tier-based gating, and the responder model made safe to use.

REFLEX:   minimal pipeline (nano, now answered as Core)
OPERATOR: intent → slim prompt → generation → 1 reflection → observer
THINKER:  full pipeline with all stages (prime, oracle, azrael, anything else)
"""
import logging

from gaia_common.utils.error_logging import log_gaia_error

logger = logging.getLogger("GAIA.AgentCore")

_NANO_MODELS = {"nano"}
_CORE_MODELS = {"core", "cpu_prime"}


def depth_for(selected_model_name: str) -> str:
    if selected_model_name in _NANO_MODELS:
        depth = "REFLEX"
    elif selected_model_name in _CORE_MODELS:
        depth = "OPERATOR"
    else:
        depth = "THINKER"
    logger.info("[PIPELINE_DEPTH] %s (model: %s)", depth, selected_model_name)
    return depth


def note_routing(selected_model_name: str, pipeline_depth: str) -> None:
    """To the event buffer, phrased as "selected tier" rather than "Model: X": the
    summary surfaces in introspection contexts, and no reader (the LLM via
    world_state included) should parse it as an identity claim."""
    try:
        from gaia_common.event_buffer import log_event
        log_event("routing", f"selected tier: {selected_model_name} (depth={pipeline_depth})",
                  source="agent_core",
                  details={"model": selected_model_name, "depth": pipeline_depth})
    except Exception:
        pass


def wrap_raw(model_pool, selected_model_name: str, selected_model):
    """A raw llama_cpp.Llama that escaped into the pool (some scripts/tests assign
    directly to model_pool.models) is wrapped in SafeModelProxy."""
    try:
        llama_mod = __import__("llama_cpp")
        Llama = getattr(llama_mod, "Llama", None)
        if Llama is not None and isinstance(selected_model, Llama):
            # o9dh/saq3: model_pool.py (the public shim) never re-exported
            # SafeModelProxy; importing it from there raised on every call.
            from gaia_core.models._model_pool_impl import SafeModelProxy
            wrapped = SafeModelProxy(selected_model, pool=model_pool, role=selected_model_name)
            try:
                model_pool.models[selected_model_name] = wrapped
            except Exception:
                logger.debug("AgentCore: failed to replace pool entry with proxy for %s",
                             selected_model_name, exc_info=True)
            logger.warning("AgentCore: wrapped raw llama_cpp.Llama for '%s' into SafeModelProxy",
                           selected_model_name)
            return wrapped
    except Exception:
        logger.debug("AgentCore: runtime wrapping guard failed for %s", selected_model_name, exc_info=True)
    return selected_model


def no_model(selected_model_name: str, selected_model):
    """Generator: with no model to answer, says so and returns True."""
    if selected_model:
        return False
    log_gaia_error(logger, "GAIA-CORE-065", f"model={selected_model_name}")
    yield {"type": "token", "value": (
        "**[GAIA-CORE-065]** I am currently unable to process your request — "
        "my primary model is busy or unavailable. This has been logged for self-diagnosis."
    )}
    return True
