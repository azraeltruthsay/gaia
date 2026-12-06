"""The slim path: OPERATOR's clean generate → check → respond, without the
full pipeline (planning, audit, reflection, debate, observer). The Knowledge
Router grounded it before. OPERATOR answers here or in a direct fallback;
THINKER falls through to the full pipeline when the slim path declines.
"""
import logging

import regex as re

from gaia_common.protocols.cognition_packet import ToolExecutionStatus
from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags

logger = logging.getLogger("GAIA.AgentCore")

_DIRECT_SYSTEM = "You are GAIA, created by Azrael. Answer directly and concisely."


def wanted(agent, plan, user_input: str, selected_model_name: str, pipeline_depth: str,
           intent_reading, tool_already_executed: bool) -> bool:
    from gaia_core.cognition.agent_core import _config_bool
    return (not tool_already_executed
            and _config_bool(agent.config, '_slim_prompt', True)
            and (pipeline_depth == "OPERATOR" or agent._should_use_slim_prompt(
                plan, user_input, selected_model_name=selected_model_name,
                minds=intent_reading.wait_minds(timeout=1.0) if intent_reading is not None else None)))


def after_reply(agent, packet, plan, user_input: str, session_id: str, text: str, history, grounding_ctx) -> None:
    # Most confabulations caught (Howeidi-in-AGI, a made-up Super Bowl in a
    # weather reply) came from the slim path, so the detector runs here too.
    try:
        from gaia_core.cognition.consistency_detector import schedule_consistency_check
        schedule_consistency_check(user_input=user_input or "", final_response=text,
                                   session_id=session_id, packet=packet, history=history)
    except Exception:
        logger.debug("Consistency check (slim path) failed to schedule", exc_info=True)
    if grounding_ctx and grounding_ctx.has_grounding:  # post-response learning
        try:
            from gaia_core.cognition.knowledge_router import save_learned_knowledge
            best = grounding_ctx.best_result.source if grounding_ctx.best_result else "unknown"
            save_learned_knowledge(user_input, text[:500], best, True, plan.intent or "general")
        except Exception:
            pass
    # 6afh: did the answer come from its lookups? (async)
    try:
        agent._lookup_feedback(text, packet)
    except Exception:
        logger.debug("Lookup memory feedback hook failed", exc_info=True)


def direct(agent, packet, user_input: str, session_id: str, selected_model_name: str, grounding_ctx):
    """Generator: OPERATOR's last try when the slim path returned nothing; always ends the turn."""
    logger.info("OPERATOR slim path returned None — direct generation fallback")
    ground = grounding_ctx.format_for_prompt(max_chars=400) if grounding_ctx and grounding_ctx.has_grounding else ""
    # Lowercase section prefix: ALL-CAPS labels were quoted verbatim ("the REFERENCE DATA shows...").
    asked = f"Reference data:\n{ground}\n\nUser question: {user_input}" if ground else user_input
    try:
        res = agent.model_pool.forward_to_model(
            selected_model_name,
            messages=[{"role": "system", "content": _DIRECT_SYSTEM}, {"role": "user", "content": asked}],
            max_tokens=256, temperature=agent.config.temperature)
        text = strip_think_tags(res["choices"][0]["message"]["content"]).strip()
        text = agent._suppress_repetition(text)
        text = re.sub(r'\s*\b(?:user|assistant)\s*$', '', text, flags=re.IGNORECASE).strip()
        if text and len(text) > 5:
            header = agent._build_response_header(selected_model_name, packet, None, None, None)
            agent.session_manager.add_message(session_id, "assistant", text)
            yield {"type": "token", "value": header + text}
            return
    except Exception:
        logger.debug("OPERATOR direct fallback failed", exc_info=True)
    yield {"type": "token", "value": "I'm having difficulty processing that right now. Could you rephrase?"}


def run(agent, packet, plan, user_input: str, session_id: str, source, metadata, *, history,
        selected_model_name, pipeline_depth, grounding_ctx):
    """Generator; returns (packet, ended)."""
    text = agent._run_slim_prompt(selected_model_name, user_input, history, plan.intent,
                                  session_id=session_id, source=source, metadata=metadata, packet=packet)
    if text is not None:
        # 5jl2: the whole-block dedup every other branch applies (small models
        # echo a recently seen turn within one completion), then the cross-turn
        # check against her own previous reply. Both the reply and what is
        # remembered are the deduped version.
        text = agent._suppress_repetition(text)
        text = agent._guard_against_echo(text, history, user_input, selected_model_name)
        responding = getattr(agent, '_last_responding_model', None) or selected_model_name
        header = agent._build_response_header(responding, packet, None, None, None)
        agent.session_manager.add_message(session_id, "assistant", text)
        yield {"type": "token", "value": header + text}
        after_reply(agent, packet, plan, user_input, session_id, text, history, grounding_ctx)
        return packet, True
    if pipeline_depth == "OPERATOR":
        yield from direct(agent, packet, user_input, session_id, selected_model_name, grounding_ctx)
        return packet, True
    # The slim path declined (e.g. a low-confidence recitation): tool routing
    # gathers real content before the full pipeline.
    if not (packet.tool_routing and packet.tool_routing.execution_status == ToolExecutionStatus.EXECUTED):
        logger.info("Slim prompt declined — attempting tool routing for web_search")
        packet = agent._run_tool_routing_loop(packet=packet, user_input=user_input, session_id=session_id,
                                              source=source, metadata=metadata)
        if packet.tool_routing and packet.tool_routing.execution_status == ToolExecutionStatus.EXECUTED:
            logger.info("Tool routing succeeded after slim prompt decline — continuing with enhanced context")
    return packet, False
