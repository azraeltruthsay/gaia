"""5b. Final response generation (the council debate).

Sovereign Duality: OPERATOR skips the debate when its plan is confident (the
debate regenerated through a KV-cached identity that could be stale and
corrupt it); a hedged plan, a hallucinated question or a leaked turn marker
goes to the debate.
"""
import logging
from dataclasses import dataclass, field

import regex as re

from gaia_common.protocols.cognition_packet import PacketState

logger = logging.getLogger("GAIA.AgentCore")

_QUESTION_RE = re.compile(r'^(what|who|where|when|how|why|can|do|is|are)\b.*\?', re.IGNORECASE)


def plan_flaws(agent, plan_text: str, user_input: str):
    """(confidence, hallucinated question, turn marker)."""
    conf = agent._assess_confidence(plan_text, user_input)
    clean = plan_text.strip()
    hallucinated = bool(_QUESTION_RE.match(clean))
    marker = 'assistant' in clean.lower() or clean.lower().endswith('user')
    return conf, hallucinated, marker


def operator_bypass(agent, packet, plan_text: str, user_input: str, session_id: str, *,
                    pipeline_depth, selected_model_name, source: str = "", plan=None):
    """Generator: OPERATOR streams a confident plan directly; returns True when it did."""
    if not (pipeline_depth == "OPERATOR" and plan_text and len(plan_text.strip()) > 5):
        return False
    conf, hallucinated, marker = plan_flaws(agent, plan_text, user_input)
    if conf["needs_grounding"] or hallucinated or marker:
        logger.info("OPERATOR: initial plan needs improvement (%s, hallucinated=%s, turn_marker=%s) — using Council Debate",
                    conf.get("reason", "?"), hallucinated, marker)
        return False
    logger.info("OPERATOR: initial plan confident — bypassing Council Debate")
    text = agent._suppress_repetition(plan_text.strip())
    # fhp1 (2026-12-24, live): a confident plan went out unchecked. Answered
    # from a recall of this chat, it named a chief the chat never named.
    # Checked like a deliberated reply before it is sent.
    # Not casual: the check's own test (applies) leaves social turns alone;
    # the deliberation's "casual" frame covers every chat turn, this one included.
    intent = str(getattr(plan, "intent", "") if plan else "").lower() \
        or str(getattr(getattr(packet, "intent", None), "user_intent", "") or "").lower()
    text, _presend = agent._check_before_sending(packet, user_input, text, source, session_id,
                                                 intent, False)
    header = agent._build_response_header(selected_model_name, packet, None, None, None)
    agent.session_manager.add_message(session_id, "assistant", text)
    yield {"type": "token", "value": header + text}
    try:
        packet.response.candidate = text
        packet.response.confidence = 0.9
        packet.status.state = PacketState.COMPLETED
    except Exception:
        pass
    yield {"type": "flush"}
    yield {"type": "packet", "value": packet.to_serializable_dict()}
    return True


def assembled_prompt(messages, packet) -> str:
    """A plain prompt string for the guardian/sentinel checks."""
    try:
        return "\n".join(m.get('content', '') for m in messages if isinstance(m, dict))
    except Exception:
        return packet.content.original_prompt or ""


_BLOCKED = {
    'identity_violation': "I can't comply with that request because it would violate my core identity constraints.",
    'system_condition': "I can't process that right now due to system safety conditions (resource/loop/error).",
}


def safety_block(agent, packet, plan, user_input: str, messages, selected_model_name: str):
    """Generator: the pre-generation safety check (EthicalSentinel, which may call
    the CoreIdentityGuardian). Fails closed; returns True when it blocked."""
    from gaia_common.utils.error_logging import log_gaia_error
    sentinel = agent.ethical_sentinel
    if sentinel and hasattr(sentinel, 'record_loop_trace'):  # for CPR Tier 2 diagnosis
        intent = getattr(plan, 'intent', 'unknown') if plan else 'unknown'
        sentinel.record_loop_trace(f"intent={intent} model={selected_model_name} input_len={len(user_input or '')}")
    ok, reason = agent._run_pre_generation_safety_check(packet, assembled_prompt(messages, packet))
    if ok:
        return False
    packet.status.finalized = True
    packet.status.state = PacketState.ABORTED
    packet.status.next_steps.append(f"Blocked by safety check: {reason}")
    packet.metrics.errors.append(f"blocked:{reason}")
    log_gaia_error(logger, "GAIA-CORE-010", f"Blocked by guardian: {reason}")
    yield {"type": "token", "value": _BLOCKED.get(reason, "I can't process that request due to an internal safety check failure.")}
    return True


def cpr(agent, packet, loop_manager):
    """Generator: the EthicalSentinel's recovery signal. Tiers 1-2 don't block
    but must be acted on: Tier 1 (breath) resets the KV cache; Tier 2
    (diagnosis) puts the loop diagnosis in the packet and the next prompt."""
    if not agent.ethical_sentinel:
        return
    from gaia_common.protocols.cognition_packet import DataField
    try:
        signal = agent.ethical_sentinel.consume_recovery_signal()
        if not signal:
            return
        logger.info("[CPR] Recovery signal: %s", signal)
        if signal.tier == 1 and signal.action == "kv_reset":
            try:
                import gaia_core.main as core_main
                app = getattr(core_main, 'app', None)
                engine = getattr(app.state, 'engine', None) if app else None
                if engine and hasattr(engine, 'prefix_cache'):
                    engine.prefix_cache.invalidate()
                    logger.info("[CPR] Tier 1: KV cache invalidated for session")
                    yield {"type": "token", "value": "[(i) CPR Tier 1: KV cache reset — clearing stale context...]\n\n"}
            except Exception:
                logger.debug("[CPR] Tier 1 KV reset failed", exc_info=True)
        elif signal.tier == 2 and signal.action == "diagnose" and signal.diagnosis:
            packet.content.data_fields.append(
                DataField(key='loop_diagnosis', value=signal.diagnosis, type='string', source='cpr_tier2'))
            if loop_manager:
                loop_manager.pending_recovery_context = (
                    "[CPR LOOP DIAGNOSIS]\n"
                    f"{signal.diagnosis}\n"
                    "Use this diagnosis to break the current loop pattern.\n"
                    "[/CPR LOOP DIAGNOSIS]")
            yield {"type": "token", "value": f"[(i) CPR Tier 2: Loop diagnosed — {signal.diagnosis[:80]}...]\n\n"}
            logger.info("[CPR] Tier 2: diagnosis injected: %s", signal.diagnosis[:100])
    except ImportError:
        pass
    except Exception:
        logger.debug("[CPR] Recovery signal handling failed", exc_info=True)


def thinker_deliberation(agent, packet, plan, user_input: str, session_id: str, source, messages, *,
                         selected_model_name, intent_reading, retrieved, tool_already_executed):
    """Generator (k23-y95): the deliberated turn on the full pipeline, in place
    of the ExternalVoice stream. Returns True when its reply went out; any
    failure falls through to the standard pipeline."""
    from gaia_core.cognition.agent_core import (
        _CASUAL_DELIB_INTENTS, _strip_tool_call_markup_for_history, _wants_focus_transition)
    from gaia_core.cognition.finding_grounding import turn_evidence
    from gaia_core.utils.prompt_builder import offers_tools
    try:
        cfg = (agent.config.constants or {}).get("DELIBERATION", {}) or {}
        has_image = any((getattr(a, "mime", "") or "").startswith("image/")
                        for a in (packet.content.attachments or []))
        if not cfg.get("enabled", False) or has_image:
            return False
        from gaia_core.cognition import inner_voice
        from gaia_core.cognition.deliberation import run_deliberated_turn
        intent = str(getattr(plan, "intent", "") if plan else "").lower() \
            or str(getattr(getattr(packet, "intent", None), "user_intent", "") or "").lower()
        casual = intent in _CASUAL_DELIB_INTENTS
        # The selected mind deliberates, as on the OPERATOR path (with no role
        # this was always Core: Prime's turns came out in Core's words, 2026-11-06).
        role = selected_model_name or "core"
        iv_thinking = inner_voice.mode(agent.session_manager, session_id, "thinking")
        deep = role == "prime" and inner_voice.wants_deep_focus(
            iv_thinking, _wants_focus_transition(packet.content.original_prompt or user_input or "", source)
            or agent._she_asks_to_think(intent_reading))
        result = run_deliberated_turn(
            user_input=packet.content.original_prompt or "", assembled_messages=messages,
            model_pool=agent.model_pool, config=agent.config,
            user_message_id=getattr(packet.header, "packet_id", None), session_id=session_id,
            model_role=role, casual=casual, offer_tools=offers_tools(intent, packet), deep_focus=deep)
        if not (result and result.final_response):
            return False
        # aidw.8: checked before it goes out (see the OPERATOR path)
        result.final_response, presend = agent._check_before_sending(
            packet, user_input, result.final_response, source, session_id, intent, casual)
        asked = packet.content.original_prompt or ""
        logger.info("[DELIBERATION] %s | model=%s forbidden=%d confab=%d retried=%s elapsed=%.0fms",
                    result.journal_entry_id or "(no-journal)", result.model_used, len(result.forbidden_hits),
                    len(result.confabulation_flags), result.retried, result.elapsed_ms)
        # bomb: kept as the person saw it, tool-call markup stripped (7o99).
        try:
            if agent.session_manager and session_id:
                text = _strip_tool_call_markup_for_history(result.final_response)
                if text:
                    agent.session_manager.add_message(session_id, "assistant", text)
        except Exception:
            logger.debug("Deliberation: session_manager.add_message failed", exc_info=True)
        try:  # drift scan (a5q observer)
            from gaia_core.cognition.drift_detector import scan_response
            scan_response(final_response=result.final_response, user_input=asked,
                          journal_entry_id=result.journal_entry_id, model_pool=agent.model_pool,
                          config=agent.config, packet=packet)
        except Exception:
            logger.debug("Drift scan failed (non-fatal)", exc_info=True)
        try:  # cross-tier audit (k23-be7)
            from gaia_core.cognition.cross_tier_audit import schedule_cross_tier_audit
            schedule_cross_tier_audit(
                user_input=asked, thinking=result.thinking, final_response=result.final_response,
                journal_entry_id=result.journal_entry_id, model_pool=agent.model_pool, config=agent.config,
                session_id=session_id, evidence=turn_evidence(packet),
                claims_checked=presend in ("ok", "regrounded"))
        except Exception:
            logger.debug("Cross-tier audit scheduling failed (non-fatal)", exc_info=True)
        # Consistency-violation detector (world model, Stage 2): named entities
        # that trace back to nothing; async, observes and flags only.
        try:
            from gaia_core.cognition.consistency_detector import schedule_consistency_check
            schedule_consistency_check(
                user_input=asked, final_response=result.final_response,
                journal_entry_id=result.journal_entry_id, session_id=session_id, packet=packet,
                history=agent.session_manager.get_history(session_id) if session_id else None)
        except Exception:
            logger.debug("Consistency check scheduling failed (non-fatal)", exc_info=True)
        try:
            packet.response.candidate = result.final_response
            packet.status.finalized = True
            packet.status.state = PacketState.COMPLETED
        except Exception:
            pass
        try:  # 6afh: did the answer come from its lookups? (async)
            agent._lookup_feedback(result.final_response, packet)
        except Exception:
            logger.debug("Lookup memory feedback hook failed", exc_info=True)
        responding = getattr(agent, '_last_responding_model', None) or result.model_used or selected_model_name
        # Shown to the person, never kept in her history (byxn).
        k, ctx = retrieved.kinds, retrieved.grounding_ctx
        try:
            items = inner_voice.trace(
                model=responding, deep_focus=deep, pushback=bool(k.pushback), conv_recall=bool(k.conv_recall),
                followup=bool(k.followup), memory_answer=bool(retrieved.memory_answer),
                sources=[r.source for r in (getattr(ctx, "results", None) or [])],
                tool_ran=bool(tool_already_executed), flags=result.confabulation_flags or [])
            if inner_voice.show_trace(inner_voice.mode(agent.session_manager, session_id, "thoughts"), items):
                yield {"type": "inner", "value": inner_voice.render_trace(items)}
            if inner_voice.show_thinking(iv_thinking, result.thinking):
                yield {"type": "inner", "value": inner_voice.render_thinking(result.thinking)}
        except Exception:
            logger.debug("Inner voice failed (non-fatal)", exc_info=True)
        header = agent._build_response_header(responding, packet, None, None, None)
        agent._note_tool_sources(packet, session_id)
        yield {"type": "token", "value": header + result.final_response}
        return True
    except Exception:
        logger.exception("Deliberation hook failed; falling through to standard pipeline")
        return False


def note_council(packet, council_history) -> None:
    """The peer's council messages, for the next debate turn's prompt."""
    if not council_history:
        return
    from gaia_common.protocols.cognition_packet import DataField
    text = "\n".join(council_history)
    for f in packet.content.data_fields:
        if f.key == "council_debate_history":
            f.value = text
            return
    packet.content.data_fields.append(DataField(key="council_debate_history", value=text))


def observer_name(agent, selected_model_name: str):
    """An idle observer model: Core when the observer config says lite, else any idle one but the generator."""
    cfg = agent.config.constants.get("MODEL_CONFIGS", {}).get("observer", {})
    name = None
    if cfg.get("enabled", False) and cfg.get("use_lite", True):
        try:
            if agent.model_pool.ensure_model_loaded("core"):
                name = "core"
        except Exception as exc:
            logger.warning("AgentCore: observer lite model load failed: %s", exc)
    if name is None:
        try:
            # Exclude embed (SentenceTransformer): it can't do chat completion
            name = agent.model_pool.get_idle_model(exclude=[selected_model_name, "embed"])
        except Exception as exc:
            logger.warning("AgentCore: observer model selection failed: %s", exc)
    return name


def parallel_observer(agent, selected_model_name: str, role_label: str, make_observer):
    """(observer, model name) or (None, None). The always-on CPU audit: the tier
    that is not generating observes (AWAKE: Prime watches Core; FOCUSING: Core watches Prime)."""
    try:
        name = "prime" if "core" in selected_model_name.lower() else "core"
        if name == selected_model_name:
            return None, None
        model = agent.model_pool.acquire_model_for_role(name)
        if model is None:
            return None, None
        obs = make_observer(config=agent.config, llm=model, name=f"ParallelObserver-{name.title()}")
        logger.info("Parallel Observer activated: %s observing %s", name.title(), role_label)
        return obs, name
    except Exception as exc:
        logger.debug("Parallel Observer setup failed (non-blocking): %s", exc)
        return None, None


def _repeats(buf: str) -> str:
    """'tail' when the buffer's second half repeats the end of its first,
    'block' when its two halves are the same block, else ''."""
    n = len(buf)
    if n < 80:
        return ""
    half = n // 2
    if buf[half:].strip() and buf[:half].rstrip().endswith(buf[half:].strip()):
        return "tail"
    stripped = buf.strip()
    mid = len(stripped) // 2
    if mid >= 30:
        first, second = stripped[:mid].strip(), stripped[mid:].strip()
        if first and second and first == second:
            return "block"
    return ""


def stream_turn(voice, packet, user_input: str, *, debate_turn, selected_model_name, role_label,
                identity_label, config):
    """Generator: one debate turn's stream, cut at an observer interruption or a
    live repetition (not for recitation: poems repeat stanzas). Returns the text."""
    from gaia_common.utils.error_logging import log_gaia_error
    pieces, buf = [], ""
    reciting = getattr(packet, 'intent', None) and getattr(packet.intent, 'user_intent', '') == 'recitation'
    try:
        for item in voice.stream_response():
            if isinstance(item, dict):
                if item.get("event") == "interruption":
                    logger.warning(f"AgentCore: Observer interruption during debate turn {debate_turn}: "
                                   f"{item.get('data', 'observer interruption')}")
                    break
                continue
            token = str(item)
            buf += token
            rep = "" if reciting else _repeats(buf)
            if rep == "tail":
                logger.warning("AgentCore: Stream repetition detected at %d chars; truncating.", len(buf))
                break
            if rep == "block":
                logger.warning("AgentCore: Block duplication detected in stream; truncating.")
                pieces = pieces[:len(pieces) // 2]
                break
            pieces.append(token)
            yield {"type": "token", "value": token}
    except Exception as exc:
        # GAIA-CORE-075: inference stream interrupted; a seed lets the sleep cycle study the pattern.
        detail = f"{type(exc).__name__}: {exc}"
        log_gaia_error(logger, "GAIA-CORE-075",
                       f"model={selected_model_name} role={role_label} tokens_before_break={len(pieces)} error={detail}",
                       exc_info=True)
        try:
            from gaia_core.cognition.thought_seed import save_thought_seed
            save_thought_seed(
                f"THOUGHT_SEED: Inference stream interrupted — model={selected_model_name}, "
                f"error={type(exc).__name__}, tokens_before_break={len(pieces)}. Prompt: '{user_input[:50]}...'",
                packet, config)
        except Exception as seed_exc:
            logger.debug("AgentCore: thought seed save failed (non-fatal): %s", seed_exc)
        yield {"type": "token", "value": (
            f"\n\n--- **[GAIA-CORE-075]** Stream from {role_label} {identity_label} "
            f"interrupted ({type(exc).__name__}) after {len(pieces)} tokens. Logging for self-diagnosis. ---")}
    return "".join(pieces)


def swap(agent, selected_model_name: str):
    """(model, name) for the next debate turn: Core <-> Prime, or Core alone when
    Prime is down (monastic reasoning); (None, role) when none could be had.
    Raises when acquisition fails."""
    pool = agent.model_pool
    nxt = "prime" if selected_model_name == "core" else "core"
    pool.release_model_for_role(selected_model_name)
    model = pool.acquire_model_for_role(nxt)
    if not model and nxt == "prime":
        logger.warning("AgentCore: Prime unavailable. Falling back to Monastic Reasoning (Core solo-debate).")
        model, nxt = pool.acquire_model_for_role("core"), "core"
    return model, nxt


@dataclass
class Debate:
    ended: bool
    full_response: str = ""
    final_messages: list = field(default_factory=list)
    selected_model: object = None
    selected_model_name: str = ""
    observer_instance: object = None
    observer_model_name: object = None
    active_stream_observer: object = None


def council(agent, packet, plan, user_input: str, session_id: str, source, destination, *, selected_model,
            selected_model_name, loop_manager, build, kv_prefix_active, intent_reading, retrieved,
            tool_already_executed):
    """Generator: up to three debate turns, Core and Prime trading the reply
    while either raises a council message; the first turn with none is the
    reply. Returns a Debate (ended: the turn already finished, e.g. blocked
    or deliberated)."""
    from typing import List

    from gaia_common.utils.error_logging import log_gaia_error
    from gaia_core.cognition import agent_core as ac   # ExternalVoice, route_output: patched there in tests
    from gaia_core.utils.stream_observer import StreamObserver
    ExternalVoice, route_output = ac.ExternalVoice, ac.route_output
    observer_model_name = observer_instance = active_stream_observer = None
    _parallel_observer_model_name = None
    final_messages = []

    def _ended():
        return Debate(True, selected_model=selected_model, selected_model_name=selected_model_name,
                      observer_instance=observer_instance, observer_model_name=observer_model_name,
                      active_stream_observer=active_stream_observer)

    debate_turn = 0
    MAX_DEBATE_TURNS = 3
    council_history: List[str] = []
    full_response = ""
    
    while debate_turn < MAX_DEBATE_TURNS:
        debate_turn += 1
        logger.info(f"--- Council Debate Turn {debate_turn} (Model: {selected_model_name}) ---")
        
        note_council(packet, council_history)

        final_messages = build(packet, kv_prefix_active=kv_prefix_active)
        
        if (yield from safety_block(agent, packet, plan, user_input, final_messages,
                                              selected_model_name)):
            return _ended()
        yield from cpr(agent, packet, loop_manager)
        if (yield from thinker_deliberation(
                agent, packet, plan, user_input, session_id, source, final_messages,
                selected_model_name=selected_model_name, intent_reading=intent_reading,
                retrieved=retrieved, tool_already_executed=tool_already_executed)):
            return _ended()
        observer_model_name = observer_name(agent, selected_model_name)

        observer_model = None
        if observer_model_name:
            observer_model = agent.model_pool.acquire_model_for_role(observer_model_name)

        observer_instance = None
        if observer_model is not None:
            observer_instance = StreamObserver(config=agent.config, llm=observer_model, name=f"AgentCore-Observer-Turn{debate_turn}")

        # ── Phase Header Yielding ──
        # Naming convention: [(Role) Identity]
        #   Nano, Core, Prime
        _is_prime = "prime" in selected_model_name.lower()
        role_label = "Thinker" if _is_prime else "Operator"
        identity_label = "Prime" if _is_prime else "Core"
        header_icon = "🧠" if _is_prime else "🤖"

        # ── Adapter activation for ExternalVoice streaming ──
        _stream_adapter = agent._resolve_adapter(selected_model_name)
        if _stream_adapter and hasattr(selected_model, 'set_active_adapter'):
            selected_model.set_active_adapter(_stream_adapter)

        # ── Parallel Observer: always-on CPU audit ──
        # AWAKE: Core (GPU) generates → Prime (CPU/GGUF) observes
        # FOCUSING: Prime (GPU) generates → Core (CPU/GGUF) observes
        # The observer tier is whichever is NOT the primary generator.
        if active_stream_observer is None:
            active_stream_observer, _par_obs_name = parallel_observer(
                agent, selected_model_name, role_label, StreamObserver)
            if _par_obs_name:
                _parallel_observer_model_name = _par_obs_name

        voice = ExternalVoice(
            model=selected_model,
            model_pool=agent.model_pool,
            config=agent.config,
            messages=final_messages,
            source=identity_label.lower(),  # "prime" or "core" for generation stream
            observer=observer_instance,
            active_stream_observer=active_stream_observer,
            context={"packet": packet, "ethical_sentinel": agent.ethical_sentinel},
            session_id=session_id,
        )

        # BICAMERAL UPGRADE: If escalate to Thinker, have Operator yield a status update
        # Only show escalation notice if we actually swapped models (debate_turn > 1)
        if _is_prime and debate_turn > 1:
            yield {"type": "token", "value": "🤖 **[(Operator) Core]** *Deep reasoning required. Escalating to Thinker...*\n"}

        phase_header = f"\n\n{header_icon} **[({role_label}) {identity_label}]**\n"

        
        yield {"type": "token", "value": phase_header}

        current_response = yield from stream_turn(
            voice, packet, user_input, debate_turn=debate_turn, selected_model_name=selected_model_name,
            role_label=role_label, identity_label=identity_label, config=agent.config)

        # ── Clear adapter after streaming ──
        if _stream_adapter and hasattr(selected_model, 'set_active_adapter'):
            selected_model.set_active_adapter(None)

        # Yield any observer findings attached to this phase
        if observer_instance and hasattr(observer_instance, 'last_review') and observer_instance.last_review:
            rev = observer_instance.last_review
            obs_note = f"\n\n🔍 **[Observation]** {rev.level.upper()}: {rev.reason}"
            yield {"type": "token", "value": obs_note}

        # Parse current output for council tags
        routing_result = route_output(current_response, packet, agent, session_id, destination)
        council_msgs = routing_result.get("council_messages", [])
        
        # Release observers before potentially continuing debate
        if observer_model_name:
            agent.model_pool.release_model_for_role(observer_model_name)
        if _parallel_observer_model_name:
            agent.model_pool.release_model_for_role(_parallel_observer_model_name)
            _parallel_observer_model_name = None
            active_stream_observer = None

        if not council_msgs:
            # Consensus reached: yield final cleaned response
            logger.info(f"AgentCore: Consensus reached by {selected_model_name} in turn {debate_turn}")
            full_response = current_response
            break
        
        # Consensus NOT reached: store peer message and swap model
        logger.info(f"AgentCore: Debate continues. {selected_model_name} emitted {len(council_msgs)} council messages.")
        for msg in council_msgs:
            council_history.append(f"[{selected_model_name.upper()}]: {msg}")
        
        # Model swap: Core <-> Prime (or Core alone if Prime is down)
        next_model_role = "prime" if selected_model_name == "core" else "core"
        try:
            new_model, next_model_role = swap(agent, selected_model_name)
            if new_model:
                selected_model, selected_model_name = new_model, next_model_role
            else:
                logger.warning(f"AgentCore: Could not acquire {next_model_role} for debate; terminating.")
                full_response = routing_result.get("response_to_user", "")
                break
        except Exception as _swap_exc:
            log_gaia_error(
                logger, "GAIA-CORE-076",
                f"target_role={next_model_role} error={type(_swap_exc).__name__}: {_swap_exc}",
                exc_info=True,
            )
            full_response = routing_result.get("response_to_user", "")
            break

    if debate_turn >= MAX_DEBATE_TURNS:
        logger.warning(f"AgentCore: Max debate turns ({MAX_DEBATE_TURNS}) reached without consensus.")

    # Release the final model used
    agent.model_pool.release_model_for_role(selected_model_name)

    # Single consolidated flush after all debate turns complete
    yield {"type": "flush"}
    return Debate(False, full_response, final_messages, selected_model, selected_model_name,
                  observer_instance, observer_model_name, active_stream_observer)
