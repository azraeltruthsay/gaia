"""Initial planning (4): the full pipeline's first generation, the plan the
debate refines. Its prompt, thinking, token budget and temperature come from
her reading where she has one (d3px.5); the label only without it.
"""
import json
import logging
import sys
import types
from typing import Optional

from gaia_common.protocols.cognition_packet import ReflectionLog
from gaia_common.utils.error_logging import log_gaia_error
from gaia_common.utils.thoughtstream import write as ts_write
from gaia_core.cognition.intent_shadow import minds_reply_shape

logger = logging.getLogger("GAIA.AgentCore")

_COMPLEX_INTENTS = {"planning", "analysis", "debugging", "code", "explanation", "architecture", "research"}
# Intent-based token caps: only without her reading (they starved 162 of 847 held out).
INTENT_TOKEN_CAPS = {
    "recitation": 1024, "greeting": 128, "time": 64,
    "chat": 512, "identity": 256, "status": 512,
    "comprehension": 512, "clarification": 512,
    "correction": 512, "feedback": 512,
    "planning": 4096, "code": 8192, "analysis": 4096,
    "debugging": 4096, "explanation": 2048, "research": 4096,
    "brainstorming": 2048,
}


def wants_thinking(agent, packet, plan, user_input: str, session_id: str, source, intent_reading) -> bool:
    """d3px.5: thinking when it's asked for, by the person (focus) or by her own
    reading (both minds depth=think); the label set only without a two-mind
    reading. On Core the flag changes nothing (measured 2026-12-06); on Prime
    it's deep focus, ~20-40 s."""
    from gaia_core.cognition.agent_core import _wants_focus_transition
    think_minds = None
    try:
        if intent_reading is not None:
            from gaia_core.cognition import intent_shadow
            think_minds = intent_shadow.minds_want_to_think(intent_reading.wait_minds(timeout=1.0))
    except Exception:
        logger.debug("think reading failed", exc_info=True)
    try:
        from gaia_core.cognition import inner_voice
        asked = inner_voice.wants_deep_focus(
            inner_voice.mode(agent.session_manager, session_id, "thinking"),
            _wants_focus_transition(packet.content.original_prompt or user_input or "", source))
    except Exception:
        asked = False
    on = asked or ((plan.intent in _COMPLEX_INTENTS if plan else True) if think_minds is None else think_minds)
    if not on:
        logger.info("Thinking off: not asked for (intent %s)", plan.intent if plan else "none")
    return on


def budget(agent, plan, shape, thinking: bool, reciting: bool):
    """(max_tokens, temperature)."""
    cap = shape["cap"] if shape is not None else INTENT_TOKEN_CAPS.get(plan.intent if plan else "", 2048)
    if thinking:
        # The thought spends from the same budget: a 256-token cap would leave no reply after it.
        cap = max(cap, 4096)
    max_tokens = min(agent.config.max_tokens, cap)
    # Recitation: temperature 0 for faithful reproduction from RAG.
    temperature = 0.0 if reciting else agent.config.temperature
    if not reciting:
        # Autonomic affect capacity (3rr): affect shapes HOW she generates
        # (warmer/roomier or cooler/terser), never WHAT she says.
        try:
            from gaia_core.cognition.affect_runtime import apply_affect_modulation
            temperature, max_tokens, dbg = apply_affect_modulation(
                base_temperature=temperature, base_max_tokens=max_tokens)
            if dbg.get("reasons"):
                agent.logger.info("Affect capacity: temp→%.2f tokens→%d (%s)",
                                  temperature, max_tokens, "; ".join(dbg["reasons"]))
        except Exception:
            agent.logger.debug("affect capacity modulation skipped", exc_info=True)
    return max_tokens, temperature


def response_text(res) -> str:
    """A completion's text, streamed (delta pieces) or whole; raises if it has none."""
    if not isinstance(res, types.GeneratorType):
        return res["choices"][0]["message"]["content"].strip()
    pieces = []
    for item in res:
        try:
            text = item.get("choices", [{}])[0].get("delta", {}).get("content")
            if text:
                pieces.append(text)
                continue
        except Exception:
            pass
        try:
            text = item.get("choices", [{}])[0].get("message", {}).get("content")
            if text:
                pieces.append(text)
        except Exception:
            logger.debug("AgentCore: plan stream piece unparseable: %s", type(item))
    return "".join(pieces).strip()


def _dump(messages) -> None:
    """The assembled messages to stderr, to confirm what the model receives."""
    try:
        print("===ASSEMBLED_PLAN_MESSAGES_START===", file=sys.stderr)
        print(json.dumps(messages, default=str, ensure_ascii=False, indent=2)[:20000], file=sys.stderr)
        print("===ASSEMBLED_PLAN_MESSAGES_END===", file=sys.stderr)
    except Exception:
        logger.exception("AgentCore: failed to dump plan_messages to stderr")


def initial(agent, packet, plan, user_input: str, session_id: str, source, metadata, *,
            build, selected_model_name, intent_reading):
    """Generator; returns the initial plan text, or None when the turn ended on an error."""
    try:
        pid = getattr(packet.header.persona, 'identity_id', None)
        fields = [(getattr(df, 'key', None), getattr(df, 'value', None))
                  for df in getattr(packet.content, 'data_fields', [])]
        logger.warning("AgentCore: packet persona.identity_id=%s, content.data_fields=%s", pid, fields)
    except Exception:
        logger.exception("AgentCore: failed to log packet identity/data_fields")
    # KV prefix: the engine's prefix cache holds the static foundation, so the
    # prompt builder skips those sections (~50% fewer tokens).
    kv_prefix_active = selected_model_name in ("core", "prime")
    shape = minds_reply_shape(intent_reading.wait_minds(timeout=1.0) if intent_reading is not None else None)
    reciting = shape["recite"] if shape is not None else plan.intent == "recitation"
    messages = build(packet, task_instruction_key="recitation" if reciting else "initial_planning",
                     kv_prefix_active=kv_prefix_active)
    _dump(messages)
    logger.warning("AgentCore: entering planning call with model=%s", selected_model_name)
    try:
        # Release any earlier acquisition so forward_to_model manages the lifecycle.
        try:
            agent.model_pool.release_model(selected_model_name)
        except Exception as exc:
            logger.warning("AgentCore: model release before planning failed for %s: %s", selected_model_name, exc)
        thinking = wants_thinking(agent, packet, plan, user_input, session_id, source, intent_reading)
        max_tokens, temperature = budget(agent, plan, shape, thinking, reciting)
        res = agent.model_pool.forward_to_model(
            selected_model_name, messages=messages, max_tokens=max_tokens, temperature=temperature,
            top_p=agent.config.top_p, adapter_name=agent._resolve_adapter(selected_model_name),
            chat_template_kwargs={"enable_thinking": thinking})
    except Exception as exc:
        log_gaia_error(logger, "GAIA-CORE-078", f"model={selected_model_name} error={type(exc).__name__}: {exc}",
                       exc_info=True)
        yield {"type": "token", "value": (f"**[GAIA-CORE-078]** Plan generation failed ({type(exc).__name__}). "
                                          f"Logged for self-diagnosis.")}
        yield {"type": "flush"}
        return None
    logger.warning("AgentCore: planning call returned type=%s", type(res))
    ts_write({"type": "planning_raw_response", "response": str(res)}, session_id, source=source,
             destination_context=metadata)
    try:
        text = response_text(res)
    except Exception as exc:
        logger.exception("AgentCore: failed to parse plan response (%s)", type(res))
        yield {"type": "token", "value": f"[plan-parse-error] {type(exc).__name__}: {exc}"}
        return None
    packet.reasoning.reflection_log.append(ReflectionLog(step="initial_plan", summary=text, confidence=0.8))
    return text


_PLAN_KEYWORDS = ("implementation plan", "detailed plan", "create a plan", "plan for adding")


def asks_for_a_plan(packet, user_input: str) -> bool:
    """The orchestrator writes a four-phase engineering plan: minutes on Prime.
    A guessed "planning" intent alone sent a question about her architecture
    there and past the portal's 5-minute timeout (2026-11-05); it takes a
    request that asks for a plan."""
    import re
    intent = getattr(packet.intent, 'user_intent', '') if packet.intent else ''
    low = (user_input or "").lower()
    return (any(kw in low for kw in _PLAN_KEYWORDS)
            or (intent == "planning" and bool(re.search(r"\bplan\b|\bimplement", low))))


def orchestrate(agent, packet, user_input: str, session_id: str, source, metadata, *,
                selected_model_name, selected_model):
    """Generator (5a): the multi-phase planning pipeline on Prime, with idle Core
    reviewing. Returns True when it answered (the debate is skipped); any
    failure falls back to the debate."""
    if not (asks_for_a_plan(packet, user_input) and selected_model_name in ("prime",)):
        return False
    from gaia_common.protocols.cognition_packet import PacketState
    try:
        from gaia_core.cognition.planning_orchestrator import run_planning_pipeline
        pool = agent.model_pool
        reviewer, rev_name = None, None
        for name in ("core", "nano"):
            if name in pool.models and name != selected_model_name:
                try:
                    reviewer, rev_name = pool.acquire_model(name), name
                    break
                except Exception:
                    continue
        logger.info("Planning orchestrator: prime=%s, reviewer=%s", selected_model_name, rev_name if reviewer else "none")
        for event in run_planning_pipeline(user_request=user_input, prime_model=selected_model,
                                           reviewer_model=reviewer, packet=packet, config=agent.config,
                                           model_pool=pool):
            yield event
        if reviewer:
            try:
                pool.release_model_for_role(rev_name)
            except Exception:
                pass
        packet.status.state = PacketState.COMPLETED
        packet.status.finalized = True
        assembled = "\n".join(s.content for s in packet.reasoning.sketchpad if s.slot == "plan_final")
        if assembled:
            packet.response.candidate = assembled
        agent.session_manager.add_message(session_id, "assistant", packet.response.candidate or "Plan generated.")
        ts_write({"type": "planning_complete", "packet_id": packet.header.packet_id}, session_id, source=source,
                 destination_context=metadata)
        yield {"type": "flush"}
        yield {"type": "packet", "value": packet.to_serializable_dict()}
        return True
    except Exception as err:
        logger.warning("Planning orchestrator failed, falling back to council debate: %s", err, exc_info=True)
        return False
