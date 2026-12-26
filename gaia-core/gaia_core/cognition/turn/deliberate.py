"""Deliberation (k23-y95): the diarized deliberated turn on the OPERATOR and
THINKER paths, when DELIBERATION.enabled. Failure-safe: any exception falls
through to the slim path.

choose() decides how she deliberates (which mind, casual or analytical frame,
adapter or bare, deep focus, engineering); check() runs code's checks on the
written answer; deliver() sends it and starts what follows a reply.
"""
import logging
from dataclasses import dataclass
from typing import Optional

import regex as re

from gaia_common.protocols.cognition_packet import PacketState
from gaia_core.cognition.finding_grounding import turn_evidence
from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags
from gaia_core.utils.prompt_builder import offers_tools, talk_by_reading

logger = logging.getLogger("GAIA.AgentCore")


@dataclass
class Choice:
    intent: str
    casual: bool
    role: str
    adapter: bool
    deep: bool
    eng_kind: Optional[str]
    iv_thinking: object


def enabled(agent, packet, tool_already_executed: bool, pipeline_depth: str) -> bool:
    constants = agent.config.constants
    if not isinstance(constants, dict):
        outer = getattr(agent.ai_manager, 'constants', None)
        constants = outer if isinstance(outer, dict) else {}
    cfg = constants.get("DELIBERATION", {}) or {}
    if not isinstance(cfg, dict):
        cfg = {}
    on = cfg.get("enabled", False)
    on = bool(on) if isinstance(on, (bool, int)) else False
    has_image = any((getattr(a, "mime", "") or "").startswith("image/")
                    for a in (packet.content.attachments or []))
    return on and not tool_already_executed and not has_image and pipeline_depth in ("OPERATOR", "THINKER")


def _engineering_kind(packet, user_input: str, grounding_ctx, source):
    """oeql: an engineering turn (her study notes are near the question), and
    what its answer can stand on; a worked problem or an explicit request for
    engineering mode counts too, without notes."""
    try:
        from gaia_core.cognition import engineering_mode
        kind = engineering_mode.turn_kind(getattr(grounding_ctx, "results", None) or [])
    except Exception:
        return None
    if not kind and source in ("web", "discord"):
        try:
            from gaia_core.cognition.nlu.intent_detection import is_worked_problem
            asked = packet.content.original_prompt or user_input or ""
            if engineering_mode.asked_for(asked) or is_worked_problem(asked):
                kind = "problem"
        except Exception:
            pass
    return kind


def choose(agent, packet, plan, user_input: str, session_id: str, source, *,
           selected_model_name, early_intent, intent_reading, retrieved) -> Choice:
    from gaia_core.cognition import inner_voice
    from gaia_core.cognition.agent_core import _CASUAL_DELIB_INTENTS, _wants_focus_transition
    k, ctx = retrieved.kinds, retrieved.grounding_ctx
    # 7n3: casual turns get the lean anti-confab-only block (no analytical
    # frame) so the felt Inner-weather line isn't diluted into a status readout.
    # d3px.5: her reading says whether this is talk; the label only without one.
    # The intent is read further down (offers_tools, the Observer), so it is
    # always set (2026-12-06: set on one branch only, it crashed every
    # deliberation with a reading).
    intent = str(getattr(plan, "intent", "") if plan else "").lower() or early_intent
    talk = talk_by_reading(packet)
    casual = talk if talk is not None else intent in _CASUAL_DELIB_INTENTS
    # The selected tier deliberates, so Prime's trained behavior isn't
    # overridden by a Core-flavored reflection pass.
    role = selected_model_name or "core"
    # 8xr4.19: a dispute of her last answer is thought through in deep mode:
    # Core reads the claim as a question about its own turn and often lacks the facts.
    if k.pushback and role != "prime" and "prime" in agent.model_pool.models:
        logger.info("[DELIBERATION] factual pushback on the last answer → deep mode (Prime)")
        role, casual = "prime", False
    # 8xr4.20 / 0vuz / 6qzb / 8wom: with grounding in hand (a follow-up's search
    # results, remembered lookups, the conversation record, her history) bare
    # Core answers from it; the adapter recited it or invented over it.
    adapter = not ((k.followup or retrieved.memory_answer or k.conv_recall or k.own_history)
                   and ctx is not None and ctx.has_grounding)
    if not adapter:
        logger.info("[DELIBERATION] grounded %s → answering from the %s (no adapter)",
                    "follow-up" if k.followup else "question",
                    "search results" if k.followup
                    else "conversation record" if k.conv_recall
                    else "history" if k.own_history
                    else "remembered lookups")
        casual = True
    # Deep focus: the person asked her to focus / think hard, or turned thinking on.
    iv_thinking = inner_voice.mode(agent.session_manager, session_id, "thinking")
    deep = role == "prime" and inner_voice.wants_deep_focus(
        iv_thinking, _wants_focus_transition(packet.content.original_prompt or user_input or "", source)
        or agent._she_asks_to_think(intent_reading))
    eng_kind = _engineering_kind(packet, user_input, ctx, source)
    # The engineering adapter is on Prime's GPU weights: in gear 1 she shifts
    # up for it and waits (Azrael, 2026-11-19).
    if eng_kind and source in ("web", "discord"):
        try:
            from gaia_core.cognition import engineering_mode, transmission
            if engineering_mode.adapter() and transmission.shift_for_engineering(session_id) \
                    and role != "prime" and "prime" in agent.model_pool.models:
                logger.info("[DELIBERATION] engineering turn → Prime with the adapter")
                role = "prime"
        except Exception:
            logger.debug("engineering shift failed", exc_info=True)
    return Choice(intent=intent, casual=casual, role=role, adapter=adapter, deep=deep,
                  eng_kind=eng_kind, iv_thinking=iv_thinking)


def _other_mind(agent, role):
    try:
        from gaia_core.cognition import engineering_mode
        return engineering_mode.other_mind(agent.model_pool, role)
    except Exception:
        return None


def check(agent, user_input: str, session_id: str, final: str, messages, grounding_ctx, eng_kind, ans_role):
    """2026-11-19 (the SSD problem): checks by code on the written answer. A
    fetched page must back it on any turn; her arithmetic is computed; an
    answer from her notes names them. Returns (final, same_mind)."""
    from gaia_core.memory.session_manager import _strip_mind_tag
    results = getattr(grounding_ctx, "results", None) or []
    try:
        from gaia_core.cognition import answer_checks as checks
        from gaia_core.cognition.self_review import chat_generator
        same_mind = chat_generator(agent.model_pool, roles=(
            "prime" if ans_role in ("prime", "cpu_prime") else "core",), max_tokens=900, temperature=0.2)
    except Exception:
        checks, same_mind = None, None
    if final and checks and eng_kind not in ("notes", "problem") and checks.web_pages(results):
        try:
            final, verdict = checks.check_page(user_input, final, results, same_mind,
                                               _other_mind(agent, ans_role), engineering=bool(eng_kind))
            logger.info("answer checks: page %s", verdict)
        except Exception:
            logger.debug("page check failed", exc_info=True)
    elif final and eng_kind == "memory":
        # Azrael: general knowledge is checked against something: her other mind answers on its own
        try:
            from gaia_core.cognition import engineering_mode
            final, verdict = engineering_mode.check_general(user_input, final, _other_mind(agent, ans_role))
            logger.info("engineering mode: general knowledge %s", verdict)
            if verdict == "disagreed":
                from gaia_core.cognition import learning_gaps
                learning_gaps.note(user_input, "disagreed", session_id)
        except Exception:
            logger.debug("engineering cross-check failed", exc_info=True)
    if final and checks:
        try:
            final, calc = checks.check_computation(user_input, final, same_mind, _other_mind(agent, ans_role))
            if calc != "skipped":
                logger.info("answer checks: computation %s", calc)
            if calc == "unsure":
                from gaia_core.cognition import learning_gaps
                learning_gaps.note(user_input, "unsure", session_id)
            final, arith = checks.check_arithmetic(user_input, final, same_mind)
            if arith != "ok":
                logger.info("answer checks: arithmetic %s", arith)
            if eng_kind == "notes" and same_mind is not None and checks.points_without_answering(final):
                # the adapter named her notes and stopped; the same prompt without it answers from them
                redo = (same_mind(messages) or "").strip()
                if redo and not checks.points_without_answering(redo):
                    logger.info("answer checks: notes answer only pointed at the notes; re-answered without the adapter")
                    final = _strip_mind_tag(strip_think_tags(redo)).strip()
            if eng_kind == "notes":
                final = checks.cite_notes(final, results)
        except Exception:
            logger.debug("arithmetic/citation check failed", exc_info=True)
    return final, same_mind


def keep_promise(agent, packet, user_input: str, session_id: str, source, final: str, same_mind, ans_role) -> None:
    """wtfr: she said she'd look it up; now she does, after the turn, and posts
    what she found in this conversation."""
    if source in ("initiative", "heartbeat", "inner_voice") or (getattr(packet, "metadata", None) or {}).get("inner_voice"):
        return
    try:
        from gaia_core.cognition import promises
        asked = packet.content.original_prompt or user_input or ""
        if not promises.made_promise(final, asked):
            return
        from gaia_core.cognition import long_read
        sm, sid = agent.session_manager, session_id
        hist = list(sm.get_history(sid) or [])
        if not hist or hist[-1].get("content") != asked:
            hist.append({"role": "user", "content": asked})
        hist.append({"role": "assistant", "content": final})
        who = re.match(r"^\s*([A-Z][\w.-]{1,30}):", asked)
        promises.start(sid, hist, who.group(1) if who else "", same=same_mind,
                       other=_other_mind(agent, ans_role), send=long_read.push,
                       record=lambda text: sm.add_message(sid, "assistant", text),
                       still_open=promises.still_open_check(sm, sid, final))
        logger.info("promises: she said she'd look it up; doing it after the turn")
    except Exception:
        logger.debug("promise keeping failed to start", exc_info=True)


def deliver(agent, packet, user_input: str, session_id: str, result, final: str, choice: Choice, *,
            selected_model_name, retrieved, tool_already_executed, presend: str):
    """Generator: the inner voice, the reply, and what follows it (history, drift
    scan, cross-tier audit, lookup feedback, the finalized packet)."""
    from gaia_core.cognition import inner_voice
    from gaia_core.cognition.agent_core import _strip_tool_call_markup_for_history
    k, ctx = retrieved.kinds, retrieved.grounding_ctx
    asked = packet.content.original_prompt or user_input or ""
    logger.info("[DELIBERATION] %s | model=%s forbidden=%d confab=%d retried=%s elapsed=%.0fms",
                result.journal_entry_id or "(no-journal)", result.model_used,
                len(result.forbidden_hits), len(result.confabulation_flags), result.retried, result.elapsed_ms)
    responding = getattr(agent, '_last_responding_model', None) or result.model_used or selected_model_name
    header = agent._build_response_header(responding, packet, None, None, None)
    # Shown to the person, never kept in her history.
    try:
        items = inner_voice.trace(
            model=responding, deep_focus=choice.deep, pushback=k.pushback,
            conv_recall=k.conv_recall, followup=k.followup, memory_answer=retrieved.memory_answer,
            sources=[r.source for r in (getattr(ctx, "results", None) or [])],
            tool_ran=bool(tool_already_executed), flags=result.confabulation_flags or [])
        if inner_voice.show_trace(inner_voice.mode(agent.session_manager, session_id, "thoughts"), items):
            yield {"type": "inner", "value": inner_voice.render_trace(items)}
        if inner_voice.show_thinking(choice.iv_thinking, result.thinking):
            yield {"type": "inner", "value": inner_voice.render_thinking(result.thinking)}
    except Exception:
        logger.debug("Inner voice failed (non-fatal)", exc_info=True)
    agent._note_tool_sources(packet, session_id)
    yield {"type": "token", "value": header + final}
    try:
        if agent.session_manager and session_id:
            # bomb: what the person saw (tool-call markup stripped as main.py's
            # stream parser does), not the raw output: a tool-call-only pass
            # (7o99) was replayed into her context as if said in prose.
            text = _strip_tool_call_markup_for_history(final)
            if text:
                agent.session_manager.add_message(session_id, "assistant", text)
    except Exception:
        logger.debug("Deliberation: session_manager.add_message failed", exc_info=True)
    # Drift scan (a5q observer): embedding-based, ~50 ms, CAUTION-only.
    try:
        from gaia_core.cognition.drift_detector import scan_response
        scan_response(final_response=result.final_response, user_input=asked,
                      journal_entry_id=result.journal_entry_id, model_pool=agent.model_pool,
                      config=agent.config, packet=packet)
    except Exception:
        logger.debug("Drift scan failed (non-fatal)", exc_info=True)
    # Cross-tier audit (k23-be7): fire-and-forget while they read; gated and deduped inside.
    try:
        from gaia_core.cognition.cross_tier_audit import schedule_cross_tier_audit
        schedule_cross_tier_audit(
            user_input=asked, thinking=result.thinking, final_response=result.final_response,
            journal_entry_id=result.journal_entry_id, model_pool=agent.model_pool, config=agent.config,
            session_id=session_id, evidence=turn_evidence(packet),
            claims_checked=presend in ("ok", "regrounded"))
    except Exception:
        logger.debug("Cross-tier audit scheduling failed (non-fatal)", exc_info=True)
    # 6afh: did the answer come from its lookups? (async)
    try:
        agent._lookup_feedback(final, packet)
    except Exception:
        logger.debug("Lookup memory feedback hook failed", exc_info=True)
    try:
        packet.response.candidate = result.final_response
        packet.status.finalized = True
        packet.status.state = PacketState.COMPLETED
    except Exception:
        pass


def run(agent, packet, plan, user_input: str, session_id: str, source, *, build, pipeline_depth,
        selected_model_name, early_intent, intent_reading, retrieved, tool_already_executed):
    """Generator: returns True when the deliberated reply went out (the turn ends)."""
    try:
        if not enabled(agent, packet, tool_already_executed, pipeline_depth):
            return False
        from gaia_core.cognition.deliberation import run_deliberated_turn
        from gaia_core.memory.session_manager import _strip_mind_tag
        messages = build(packet)
        choice = choose(agent, packet, plan, user_input, session_id, source,
                        selected_model_name=selected_model_name, early_intent=early_intent,
                        intent_reading=intent_reading, retrieved=retrieved)
        k = retrieved.kinds
        # sj4e: her tool selector judged this turn needs no tool, and nobody
        # asked for a lookup: no tools offered (a story's "What might be
        # inside?" was answered with knowledge(search) and nothing else).
        from gaia_core.cognition.post_guard import unasked_lookup_turn
        no_tool = unasked_lookup_turn(agent, session_id, user_input)
        result = run_deliberated_turn(
            user_input=packet.content.original_prompt or user_input or "",
            assembled_messages=messages,
            model_pool=agent.model_pool,
            config=agent.config,
            user_message_id=getattr(packet.header, "packet_id", None),
            session_id=session_id,
            model_role=choice.role,
            casual=choice.casual,
            use_adapter=choice.adapter,
            # 6qzb: the record was already searched; offered tools, she ran palace(recall) on top of it.
            offer_tools=(offers_tools(choice.intent, packet) and not (k.conv_recall or k.own_history)
                         and not no_tool),
            # Deep focus: Prime thinks natively on this turn only.
            deep_focus=choice.deep,
            # v5 says "my notes don't cover that" to a calculation: problems go to Prime without it (2026-11-20)
            engineering=choice.eng_kind if choice.eng_kind != "problem" else None,
        )
        # Never a header-only "[Core]\n\n" stub (2026-05-15: an unclosed <think>
        # was stripped to nothing); and a model imitating tagged history writes
        # its own "[Core]" under the real header (8xr4.19).
        final = strip_think_tags(result.final_response or "").strip() if result else ""
        final = _strip_mind_tag(final).strip()
        if final and no_tool:
            from gaia_core.cognition.agent_core import _strip_tool_call_markup_for_history
            from gaia_core.cognition.voice_gate import only_narration
            if only_narration(_strip_tool_call_markup_for_history(final)):
                # Nothing but a call nobody needed: the ordinary path answers.
                logger.info("Deliberation: the answer was only a tool call on a no-tool turn; "
                            "the ordinary path answers (sj4e)")
                final = ""
        ans_role = (result.model_used if result else None) or choice.role
        final, same_mind = check(agent, user_input, session_id, final, messages,
                                 retrieved.grounding_ctx, choice.eng_kind, ans_role)
        # aidw.8: her statements about herself are checked before the reply goes out.
        presend = "skipped"
        if final:
            # choice.casual is the lighter frame, set for every grounded answer;
            # a dispute or a recall of this chat is checked all the same (fhp1).
            k = retrieved.kinds
            about_here = bool(k.pushback or k.conv_recall or getattr(k, "told_here", False))
            final, presend = agent._check_before_sending(
                packet, user_input, final, source, session_id, choice.intent,
                choice.casual and not about_here)
            if presend in ("regrounded", "hedged") and result:
                result.final_response = final
        if final:
            keep_promise(agent, packet, user_input, session_id, source, final, same_mind, ans_role)
        if result and final:
            yield from deliver(agent, packet, user_input, session_id, result, final, choice,
                               selected_model_name=selected_model_name, retrieved=retrieved,
                               tool_already_executed=tool_already_executed, presend=presend)
            return True
    except Exception:
        logger.exception("Deliberation hook (OPERATOR) failed; falling through to slim path")
    return False
