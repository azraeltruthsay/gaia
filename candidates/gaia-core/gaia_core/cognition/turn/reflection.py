"""Self-audit and reflection on the initial plan (full pipeline).

REFLEX and OPERATOR skip reflection (on the small Core each step amplified
self-referential drift: more identity assertions, not a better answer);
THINKER reflects with an idle model other than the generator when one is set.
A hedged or self-conflated plan is grounded and regenerated before streaming.
"""
import logging
import os

from gaia_common.protocols.cognition_packet import PacketState, ReflectionLog
from gaia_common.utils.thoughtstream import write as ts_write

logger = logging.getLogger("GAIA.AgentCore")


def audit(agent, packet, plan_text: str, pipeline_depth: str, selected_model, run_audit) -> None:
    from gaia_core.cognition.agent_core import _config_bool
    cfg = agent.config.constants.get("COGNITIVE_AUDIT", {})
    is_slim = _config_bool(agent.config, '_slim_prompt', False)
    logger.warning("AgentCore: cognitive audit gate — enabled=%s, skip_for_slim=%s, is_slim=%s",
                   cfg.get("enabled", False), cfg.get("skip_for_slim_prompt", True), is_slim)
    skip = (cfg.get("skip_for_slim_prompt", True) and is_slim) or pipeline_depth == "OPERATOR"
    if not cfg.get("enabled", False) or skip:
        return
    try:
        logger.warning("AgentCore: running cognitive self-audit...")
        run_audit(packet=packet, plan_text=plan_text, config=agent.config, llm=selected_model)
        logger.warning("AgentCore: cognitive self-audit completed successfully")
    except Exception:
        logger.warning("AgentCore: cognitive self-audit failed, continuing", exc_info=True)


def reflector(agent, selected_model_name: str, selected_model):
    """(name or None, model). GAIA_REFLECTION_MODEL picks one; else an idle
    model other than the generator; else the generator itself. A name is
    returned only when it was acquired and must be released."""
    pool = agent.model_pool
    preferred = os.getenv("GAIA_REFLECTION_MODEL", "").strip().lower()
    if preferred in ("", "prime", "selected", selected_model_name.lower()):
        return None, selected_model
    try:
        model = pool.acquire_model_for_role(preferred)
        if model is not None:
            return preferred, model
    except Exception:
        pass
    try:
        name = pool.get_idle_model(exclude=[selected_model_name])
    except Exception:
        try:
            keys = [k for k in getattr(pool, "models", {}).keys() if k != selected_model_name and k != "embed"]
            name = keys[0] if keys else None
        except Exception:
            name = None
    model = None
    if name:
        # get() lazy-loads; acquire only if it has nothing
        model = pool.get(name)
        if model is None:
            model = pool.acquire_model_for_role(name)
    return name, model if model is not None else selected_model


def _ground_if_hedged(agent, packet, text: str, user_input: str, selected_model_name: str) -> str:
    """Confidence-gated grounding: a hedged or self-conflated plan is searched
    for and regenerated, so what streams is grounded from the first token."""
    try:
        conf = agent._assess_confidence(text, user_input)
        if conf["needs_grounding"]:
            logger.info("Full pipeline confidence gate: %s (%.1f) — grounding before stream",
                        conf["reason"], conf["confidence"])
            grounded = agent._ground_and_regenerate(selected_model_name, user_input, text, conf["reason"])
            if grounded != text:
                text = grounded
                try:
                    packet.reasoning.reflection_log.append(ReflectionLog(
                        step="epistemic_grounding", summary=f"Grounded: {conf['reason']}", confidence=0.9))
                except Exception:
                    pass
    except Exception:
        logger.debug("Confidence gate failed (non-blocking)", exc_info=True)
    return text


def refine(agent, packet, plan_text: str, user_input: str, session_id: str, source, metadata, *,
           pipeline_depth, selected_model_name, selected_model, reflect, run_audit) -> str:
    """The refined plan text."""
    audit(agent, packet, plan_text, pipeline_depth, selected_model, run_audit)
    name, model = (None, selected_model) if pipeline_depth in ("REFLEX", "OPERATOR") \
        else reflector(agent, selected_model_name, selected_model)
    try:
        if pipeline_depth == "REFLEX":
            logger.info("[PIPELINE_DEPTH] REFLEX — skipping reflection")
            refined = plan_text
        elif pipeline_depth == "OPERATOR":
            logger.info("[PIPELINE_DEPTH] OPERATOR — skipping reflection (Gemma 4 identity drift prevention)")
            refined = plan_text
        else:
            refined = reflect(packet=packet, output=plan_text, config=agent.config, llm=model,
                              ethical_sentinel=agent.ethical_sentinel)
        try:
            packet.reasoning.reflection_log.append(ReflectionLog(step="refined_plan", summary=refined, confidence=0.88))
        except Exception:
            logger.debug("AgentCore: failed to append refined_plan reflection log")
        logger.debug(f"Reflection output: {refined}")
        refined = _ground_if_hedged(agent, packet, refined, user_input, selected_model_name)
        try:
            packet.status.state = PacketState.READY_TO_STREAM
            packet.status.next_steps.append("Ready for final generation")
        except Exception:
            logger.debug("AgentCore: failed to set packet to READY_TO_STREAM")
    finally:
        if name:
            try:
                agent.model_pool.release_model_for_role(name)
            except Exception:
                logger.debug("release_model_for_role failed", exc_info=True)
    ts_write({"type": "reflection-pre", "packet_id": packet.header.packet_id, "out": refined},
             session_id, source=source, destination_context=metadata)
    return refined
