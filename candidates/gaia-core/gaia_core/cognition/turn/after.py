"""After generation: the post-stream observer, output routing, what is kept
in her history, execution feedback, the thoughtstream, post-response
learning, loop detection, and the finished packet."""
import logging

import regex as re

from gaia_common.protocols.cognition_packet import PacketState, ReflectionLog
from gaia_common.utils.error_logging import log_gaia_error
from gaia_common.utils.thoughtstream import write as ts_write
from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags

logger = logging.getLogger("GAIA.AgentCore")

_FAKE_FILES_RE = re.compile(r'nonexistent file\(s\): (.+)$')


def observer_review(observer, packet, text: str):
    """Generator: the post-stream observer's note; at CAUTION over nonexistent
    files, the sentences citing them come out. Returns the text."""
    try:
        review = observer.observe(packet, text)
        note = f"[Observer] {review.level.upper()}: {review.reason}"
        if review.suggestion:
            note += f" | Suggestion: {review.suggestion}"
        logger.info("Post-stream observer review: %s", note)
        yield {"type": "token", "value": f"\n\n{note}\n"}
        m = _FAKE_FILES_RE.search(review.reason) if review.level == "CAUTION" and "nonexistent file" in review.reason else None
        if m:
            fakes = [f.strip() for f in m.group(1).split(',')]
            for fake in fakes:
                text = re.sub(r'[^\n.]*' + re.escape(fake) + r'[^\n.]*[.\n]?', '', text).strip()
            logger.info("AgentCore: Scrubbed %d confabulated file reference(s) from response", len(fakes))
    except Exception:
        logger.warning("Post-stream observer review failed; continuing without interruption.", exc_info=True)
    return text


# A role marker leaked from the chat template: a line that is only the role,
# or a line opening "assistant:". The words themselves stay ("I'm your
# assistant" was kept as "I'm your", 2026-12-06).
_ROLE_LINE_RE = re.compile(r'(?im)^[ \t]*(?:assistant|model)[ \t]*:?[ \t]*(?:\n|$)')
_ROLE_PREFIX_RE = re.compile(r'(?im)^[ \t]*assistant[ \t]*:[ \t]*')
_TRAILING_USER_RE = re.compile(r'(?i)\n[ \t]*user[ \t]*:?[ \t]*$')
_DEGENERATE_STARTS = ("i'm having trouble responding", "an unexpected error")


def history_text(reply: str):
    """(what her history keeps, whether to keep it): degenerate or
    triage-contaminated replies are not kept."""
    text = strip_think_tags(reply).strip()
    text = _ROLE_PREFIX_RE.sub('', _ROLE_LINE_RE.sub('', text))
    text = _TRAILING_USER_RE.sub('', text).strip()
    garbage = (not text or len(text) <= 5
               or any(m in text.upper() for m in ["ESCALATE", "CONFIDENCE ASSESSMENT TASK"])
               or text.lower().startswith(_DEGENERATE_STARTS))
    return text, not garbage


def keep(agent, session_id: str, source, reply: str) -> None:
    text, ok = history_text(reply)
    if ok:
        agent.session_manager.add_message(session_id, "assistant", text)
    else:
        logger.warning("Skipping session save — degenerate response: %s", text[:100])
    agent._emit_timeline_message(session_id, "assistant", source)


def execution_feedback(agent, packet, session_id: str, results, *, selected_model, observer, build, kv_prefix_active):
    """Generator: the routed actions' results go back to the model for a closing reply."""
    from gaia_core.cognition import agent_core as ac
    from gaia_core.cognition.cognitive_dispatcher import process_execution_results
    ExternalVoice = ac.ExternalVoice
    process_execution_results(results, agent.session_manager, session_id, packet)
    messages = build(packet, task_instruction_key="execution_feedback", kv_prefix_active=kv_prefix_active)
    voice = ExternalVoice(model=selected_model, model_pool=agent.model_pool, config=agent.config, messages=messages,
                          source="agent_core", observer=observer, context={"packet": packet}, session_id=session_id,
                          continuity=False)   # yj81: the turn's main reply is the one carried
    closing = "".join(str(t) for t in voice.stream_response() if isinstance(t, str))
    agent.session_manager.add_message(session_id, "assistant", closing)
    yield {"type": "token", "value": closing}


def learn(grounding_ctx, plan, user_input: str, reply: str) -> None:
    """A good grounded answer goes to MemPalace for faster retrieval next time."""
    if not (grounding_ctx and grounding_ctx.has_grounding and reply):
        return
    clean = strip_think_tags(reply).strip()
    if len(clean) <= 20 or "having trouble" in clean.lower():
        return
    try:
        from gaia_core.cognition.knowledge_router import save_learned_knowledge
        best = grounding_ctx.best_result.source if grounding_ctx.best_result else "unknown"
        save_learned_knowledge(query=user_input, answer=clean[:500], source=best, success=True,
                               domain=plan.intent if plan else "general")
    except Exception:
        logger.debug("Post-response learning failed (non-blocking)", exc_info=True)


def loop_check(loop_manager, packet, plan, session_id: str, source, metadata, text: str):
    """Generator: record the output and state; warn about or reset a loop."""
    if not (loop_manager and loop_manager.enabled):
        return
    from gaia_core.cognition.loop_recovery import cleanup_session_manager
    goal = plan.intent if plan else ""
    try:
        loop_manager.record_output(text)
        loop_manager.record_state(goal=goal, state_snapshot={
            "packet_id": packet.header.packet_id, "session_id": session_id,
            "tool_routing": packet.tool_routing.execution_status.value if packet.tool_routing else None})
        result = loop_manager.check_and_handle(session_id=session_id, packet_id=packet.header.packet_id,
                                               goal=goal, last_output=text)
        if result and result.is_loop:
            from gaia_common.protocols.cognition_packet import LoopState
            packet.loop_state = LoopState(
                detected_at=result.evidence.get("detected_at", ""), loop_type=result.primary_category.value,
                pattern=result.pattern, reset_count=result.reset_count, confidence=result.confidence,
                triggered_by=result.triggered_by, in_recovery=not result.should_warn, warned=result.should_warn)
            note = loop_manager.get_notification(result)
            body = note.get('toast', {}).get('body')
            if result.should_warn:
                yield {"type": "token", "value": f"\n\n---\n⚠️ **Loop Warning**: {body or 'Repetitive pattern detected.'}\n---"}
                log_gaia_error(logger, "GAIA-CORE-025", note.get('status_line', ''))
            else:   # a reset: recovery context goes in next turn
                yield {"type": "token", "value": f"\n\n---\n🔄 **Loop Detected**: {body or 'Resetting to try a different approach.'}\n---"}
                log_gaia_error(logger, "GAIA-CORE-026", note.get('status_line', ''))
            ts_write({"type": "loop_detection", "pattern": result.pattern, "confidence": result.confidence,
                      "action": "warn" if result.should_warn else "reset", "reset_count": result.reset_count},
                     session_id, source=source, destination_context=metadata)
        else:
            loop_manager.clear_recovery_context()
            cleanup_session_manager(session_id)   # evict the session's loop state
    except Exception:
        logger.debug("Loop detection: post-turn check failed", exc_info=True)


def dev_matrix(config, session_id: str, source) -> None:
    """Best-effort bookkeeping that must never take down its turn (2026-10-13:
    a TypeError in DevMatrixAnalyzer.__init__ escaped and the person got nothing)."""
    try:
        from gaia_core.utils.dev_matrix_analyzer import DevMatrixAnalyzer
        resolved = DevMatrixAnalyzer(config).analyze_and_update()
    except ImportError:
        return   # not migrated yet
    except Exception:
        logger.exception("dev_matrix analysis failed (non-fatal, turn continues)")
        return
    if not (resolved and "discord" in source.lower()):
        return
    for task in resolved:
        name = task.get('task', '')
        if 'discord' in name.lower():
            logger.info(f"🎉 GAIA autonomously marked '{name}' as resolved while using Discord!")
            ts_write({"type": "autonomous_task_completion", "task": name,
                      "context": "Resolved while actively using Discord integration", "source": source}, session_id)


def run(agent, packet, plan, user_input: str, session_id: str, source, destination, metadata, full_response: str, *,
        selected_model_name, selected_model, observers, grounding_ctx, loop_manager, build, kv_prefix_active):
    """Generator: everything after the reply is out. `observers` is
    (observer_instance, active_stream_observer, post_run_observer, disable_observer)."""
    from gaia_core.cognition import agent_core as ac   # route_output: patched there in tests
    from gaia_core.cognition.semantic_probe import get_session_probe_stats
    route_output = ac.route_output
    observer_instance, active_stream_observer, post_run_observer, disable_observer = observers
    if post_run_observer and not disable_observer:
        full_response = yield from observer_review(post_run_observer, packet, full_response)
    # 6afh: did the answer come from the lookups it was grounded on? (async)
    try:
        agent._lookup_feedback(full_response, packet)
    except Exception:
        logger.debug("Lookup memory feedback hook failed", exc_info=True)

    routed = route_output(full_response, packet, agent.ai_manager, session_id, destination)
    reply = routed.get("response_to_user", full_response) if isinstance(routed, dict) else full_response
    results = routed.get("execution_results", []) if isinstance(routed, dict) else []
    packet.reasoning.reflection_log.append(ReflectionLog(step="execution_results", summary=str(results)))
    logger.debug(f"User-facing response after routing: {reply}")
    # The reply already streamed in the debate loop; nothing more is yielded for
    # it. The header is still built: building it resets _last_responding_model.
    agent._build_response_header(selected_model_name, packet, observer_instance, active_stream_observer,
                                 post_run_observer)

    # The routed reply (route_output always gives one) is what is kept.
    packet.response.candidate = reply
    packet.response.confidence = 0.93   # placeholder
    agent.ai_manager.status["last_response"] = reply
    keep(agent, session_id, source, reply)
    if results:
        yield from execution_feedback(agent, packet, session_id, results, selected_model=selected_model,
                                      observer=active_stream_observer, build=build,
                                      kv_prefix_active=kv_prefix_active)

    event = {"type": "turn_end", "user": user_input, "assistant": reply}
    stats = get_session_probe_stats(session_id)
    if stats:
        event["probe_session_stats"] = stats
    ts_write(event, session_id, source=source, destination_context=metadata)
    agent.session_manager.record_last_activity()
    learn(grounding_ctx, plan, user_input, reply)
    yield from loop_check(loop_manager, packet, plan, session_id, source, metadata, full_response)

    packet.status.finalized = True
    packet.status.state = PacketState.COMPLETED
    packet.compute_hashes()
    logger.info(f"🧠 Final CognitionPacket: {packet.to_json()}")
    try:   # serializable, to avoid Enum serialization issues
        ts_write({"type": "cognition_packet", "packet": packet.to_serializable_dict()}, session_id,
                 source=source, destination_context=metadata)
    except Exception:
        logger.exception("Failed to write cognition_packet to thoughtstream using serializable dict")
    dev_matrix(agent.config, session_id, source)
