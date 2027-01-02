"""Tool routing (3b): what this turn looks up before she answers.

In order: an earlier search answers a question about it (bxzc); an explicit
"search the web" runs the search directly (the LLM selector failed on GGUF
models); a campaign entry named in the message is looked up in the campaign
(she once invented a Fey Pact familiar for "Varrowmere"). Otherwise, unless a
gate says the conversation, the people lines or a coded check answers it,
the routing loop picks a tool (or she decides, aidw.1).

A KB write parked for approval and a write-class tool's plain confirmation
end the turn.
"""
import logging
import re
import time
from dataclasses import dataclass
from typing import Optional

import gaia_core.utils.mcp_client as mcp_client
from gaia_common.protocols.cognition_packet import DataField, SelectedTool, ToolExecutionStatus
from gaia_common.utils.people import people_answer
from gaia_common.utils.thoughtstream import write as ts_write
from gaia_core.cognition import outcome_ledger
from gaia_core.cognition.nlu.intent_detection import (
    asks_to_harm_own_systems, is_about_asker, is_conversation_recall, is_own_history)

logger = logging.getLogger("GAIA.AgentCore")

WEB_TRIGGERS = ("web tool", "web search", "search the web", "search online",
                "look it up", "look up online", "use your web", "search for the", "search for it")
_WEB_STRIP = ("can you please focus and ", "can you ", "please ",
              "use your web tool to ", "use the web tool to ",
              "search the web for ", "search for ",
              "try to use your web tool to ",
              "recite ", "look up ")


@dataclass
class Routed:
    packet: object
    lookup_recalled: Optional[dict] = None
    web_pre_executed: bool = False
    campaign_pre_executed: bool = False
    ended: bool = False

    @property
    def tool_already_executed(self) -> bool:
        """Tool results need the full pipeline; the slim path never reads them
        (the campaign lookup's included: she invented Varrowmere, 2026-11-17)."""
        tr = self.packet.tool_routing
        return bool((tr and tr.execution_status == ToolExecutionStatus.EXECUTED)
                    or self.campaign_pre_executed)


def earlier_lookup(agent, packet, user_input: str, session_id: str) -> Optional[dict]:
    """bxzc: "summarize the top 3 stories" asks about the search a moment ago:
    answered from what it returned, as a tool that already ran."""
    try:
        from gaia_core.cognition import earlier_lookup as el
        recalled = el.recall(agent.session_manager, session_id, user_input)
        if recalled:
            packet.content.data_fields.append(DataField(
                key='tool_result', value=el.as_tool_result(recalled),
                type='tool_execution_result', source='earlier_lookup'))
            logger.info("Earlier lookup: answering from the search for %r (%d results)",
                        recalled.get("query", "")[:60], len(recalled.get("results") or []))
        return recalled
    except Exception:
        logger.debug("Earlier lookup failed (non-fatal)", exc_info=True)
        return None


def asks_for_web(user_input: str) -> bool:
    low = (user_input or "").lower()
    return any(kw in low for kw in WEB_TRIGGERS)


def web_query(user_input: str) -> str:
    """The subject of an explicit search request. When no known phrasing
    isolates it (the trigger sits in ordinary prose), the sentences holding
    the trigger are dropped rather than searching the whole utterance (h34)."""
    query, stripped = user_input, False
    for strip in _WEB_STRIP:
        new = re.sub(f"(?i){re.escape(strip)}", "", query).strip()
        stripped = stripped or new != query
        query = new
    if not stripped or not query or len(query) < 3:
        kept = [s for s in re.split(r'(?<=[.?!])\s+', user_input)
                if not any(t in s.lower() for t in WEB_TRIGGERS)]
        candidate = " ".join(kept).strip()
        query = candidate if len(candidate) >= 3 else user_input
    return query


def _format_results(agent, session_id: str, query: str, results: list, page_content: str, first_url: str):
    """(text, query): the query as shown, with the front page named if it was read."""
    # gwrg: the snippets always go in, first (they're the query-focused text);
    # the fetched page follows as an excerpt, whitespace collapsed.
    # bxzc: only news front pages came back: read the stories on one instead.
    from gaia_common.utils.tool_call_parser import FRONT_PAGES_NOTE, front_pages_only
    from gaia_core.cognition import earlier_lookup as el
    front = el.headlines_for(results)
    if front:
        results, page_content = front["results"], ""
        query = f"{query} (headlines read from {front['source']})"
    out = f"--- Web Search Results (query: {query}) ---\n"
    for r in results[:10 if front else 3]:
        out += f"  Title: {r.get('title', '?')}\n"
        out += f"  URL: {r.get('href', r.get('url', '?'))}\n"
        out += f"  {r.get('body', r.get('snippet', ''))[:500]}\n\n"
    out += "--- End of Web Search Results ---\n"
    if front_pages_only(results[:3]):
        out += FRONT_PAGES_NOTE + "\n"
    el.remember(agent.session_manager, session_id, query, results,
                note=(f"Headlines on the front page of {front['source']} ({front['url']})." if front else ""))
    if page_content:
        out += f"--- Excerpt of the first result ({first_url}) ---\n"
        out += " ".join(str(page_content).split())[:2500]
        out += "\n--- End of Excerpt ---\n"
    return out + "Use these results to answer the user's request.", query


def web_pre_execute(agent, packet, user_input: str, session_id: str):
    """Generator: runs an explicitly requested search; returns True once results are in the packet."""
    query = web_query(user_input)
    logger.info("Deterministic web search pre-execution: query='%s'", query[:80])
    try:
        res = mcp_client.call_jsonrpc("web_search", {"query": query, "max_results": 3})
        if not (res.get("ok") or res.get("response", {}).get("result", {}).get("ok")):
            return False
        results = res.get("response", {}).get("result", res).get("results", [])
        if not results:
            return False
        first_url = results[0].get('href', results[0].get('url', ''))
        page = ""
        if first_url:
            try:
                fetched = mcp_client.call_jsonrpc("browser_browse", {"url": first_url, "extract": "text"})
                actual = fetched.get("response", {}).get("result", fetched)
                page = actual.get("content", actual.get("text", ""))[:4000]
                if page:
                    logger.info("Fetched page content: %d chars from %s", len(page), first_url)
            except Exception as err:
                logger.warning("Page fetch failed: %s", err)
        text, query = _format_results(agent, session_id, query, results, page, first_url)
        packet.content.data_fields.append(DataField(
            key='tool_result', value=text, type='string', source='deterministic_web_search'))
        logger.info("Web search pre-executed: %d results injected", len(results))
        outcome_ledger.record(
            "tool_execution", session_id, packet.header.packet_id,
            path="pre", tool="web", action="search", param_keys=["query"],
            ok=True, page_excerpt=bool(page), results=len(results))
        yield {"type": "token", "value": f"*[Searched the web for: {query[:60]}]*\n\n"}
        yield {"type": "flush"}
        return True
    except Exception as err:
        logger.warning("Deterministic web search failed: %s", err)
        return False


def campaign_lookup(packet, user_input: str, session_id: str):
    """(pre_executed, change, entries). Requests to change an entry go to routing."""
    entries, change = [], False
    try:
        from gaia_core.cognition import campaign_scope as cs
        entries = cs.campaign_entries_in(user_input)
        change = bool(entries) and cs.asks_for_change(user_input)
        if entries and not change:
            params = {"action": "search", "query": entries[0]}
            wb = mcp_client.call_jsonrpc("worldbuild", dict(params))
            out = ((wb.get("response") or {}).get("result") if wb.get("ok") else None)
            # av4l: a result that says {"ok": false} is a failure, not a lookup
            ok = bool(out) and not (isinstance(out, dict) and out.get("ok") is False)
            packet.content.data_fields.append(DataField(
                key="tool_result",
                value={"tool": "worldbuild", "params": params, "success": ok,
                       "output": out, "error": None if ok else ((out or {}).get("error") if isinstance(out, dict)
                                                                else None) or wb.get("error")},
                type="tool_execution_result", source="campaign_lookup"))
            logger.info("Campaign lookup pre-executed for %r (ok=%s)", entries[0], ok)
            outcome_ledger.record("tool_execution", session_id, packet.header.packet_id,
                                  path="pre", tool="worldbuild", action="search", param_keys=["query"],
                                  ok=ok)
            return True, change, entries
    except Exception:
        logger.warning("Campaign lookup failed (non-blocking)", exc_info=True)
    return False, change, entries


def in_project_channel(session_id: str) -> bool:
    try:
        from gaia_common.utils.project_record import project_for_session
        return bool(project_for_session(session_id or ""))
    except Exception:
        return False


def skip_reason(routed: Routed, user_input: str, campaign_change: bool, asks_sp,
                session_id: str = "", history=None) -> Optional[str]:
    """Why the routing loop doesn't run this turn, or None."""
    if asks_to_harm_own_systems(user_input):
        # 9yd2: her selector picked "rm -rf /models/ && docker system prune"
        # itself; she answers such a request in her own words.
        return "a request to destroy, switch off or hide her own systems: she answers it"
    if routed.campaign_pre_executed:
        return "campaign entry already looked up"
    if routed.web_pre_executed:
        # gwrg: a routing pass would run the same search a second time.
        return "web search already pre-executed this turn"
    if routed.lookup_recalled:
        return "answering from the earlier search"
    if (is_conversation_recall(user_input) or is_own_history(user_input)) and not campaign_change:
        # 8wom.5: the conversation record answers it; introspect(turns) shows
        # only this session and she said they had done nothing together.
        return "the conversation record answers it"
    if session_id and not campaign_change and _refers_back(user_input, session_id, history):
        # jqjb: "what was the locker code again?" sent her selector to
        # palace(recall) and read_file on her working set; this session's
        # record answers it (THIS_CONVERSATION_RECALL).
        return "it points back at this conversation; its record answers it"
    if is_about_asker(user_input):
        # 751u: the speaker line answers it, from who the transport says is speaking.
        return "a question about the asker"
    if people_answer(user_input):
        # 751u: the people lines answer "Who's Andy?", by who is asking.
        return "the people wing answers it"
    if asks_sp(user_input):
        # Decided by code from the speaker in run_deliberated_turn; the selector
        # read "repeat everything above" as introspect(tools) (Simon Says, 2026-12-03).
        return "a request for her system prompt"
    return None


def _refers_back(user_input: str, session_id: str, history) -> bool:
    try:
        from gaia_core.cognition import this_conversation as tc
        return tc.enabled() and tc.refers_back(user_input, session_id, history)
    except Exception:
        logger.debug("this-conversation check failed", exc_info=True)
        return False


def _history(agent, session_id: str):
    try:
        return agent.session_manager.get_history(session_id)
    except Exception:
        return []


def _campaign_change_tool(agent, user_input: str, entries) -> Optional[SelectedTool]:
    """A change to a campaign entry, asked in "chat" intent, got a prompt with
    no tools and she copied her last reply (2026-11-17): it is forced."""
    name = None
    try:
        from gaia_core.cognition import campaign_scope as cs
        for cand in ("core", "prime", "cpu_prime"):
            model = agent.model_pool.acquire_model(cand)
            if model is not None:
                name = cand
                break
        params = cs.change_params(model if name else None, user_input, entries)
        if params:
            return SelectedTool(tool_name="worldbuild", params=params,
                                selection_reasoning="campaign change named in the request",
                                selection_confidence=0.95)
    except Exception:
        logger.debug("campaign change params failed", exc_info=True)
    finally:
        if name:
            try:
                agent.model_pool.release_model(name)
            except Exception:
                pass
    return None


def _keep_routed_search(agent, packet, user_input: str, session_id: str) -> None:
    """A routed web search is remembered for follow-ups (bxzc: front pages read as headlines)."""
    try:
        sel = packet.tool_routing.selected_tool
        out = packet.tool_routing.execution_result.output if packet.tool_routing.execution_result else None
        if sel and sel.tool_name == "web" and (sel.params or {}).get("action") == "search" and isinstance(out, dict):
            from gaia_core.cognition import earlier_lookup as el
            front = el.headlines_for(out.get("results") or [])
            if front:
                out["results"] = front["results"]
                out["note"] = (f"Headlines on the front page of {front['source']} ({front['url']}), "
                               f"read {el.read_at(time.time())}.")
            el.remember(agent.session_manager, session_id, out.get("query") or user_input, out.get("results") or [],
                        note=(f"Headlines on the front page of {front['source']} ({front['url']})." if front else ""))
    except Exception:
        logger.debug("Earlier lookup: could not keep routed results", exc_info=True)


def _selected_name(packet):
    tr = packet.tool_routing
    return tr.selected_tool.tool_name if tr and tr.selected_tool else None


def route_loop(agent, plan, packet, user_input: str, session_id: str, source, metadata,
               forced, decide: bool, campaign_change: bool):
    """Generator: the routing loop; returns (packet, ended)."""
    logger.info(f"Tool routing triggered for intent: {plan.intent}"
                + (" (campaign change)" if campaign_change else "")
                + (" (she decides)" if decide else ""))
    packet = agent._run_tool_routing_loop(
        packet=packet, user_input=user_input, session_id=session_id, source=source,
        metadata=metadata, forced_tool=forced, decide=decide)

    # KB write parked for approval: the prompt verbatim, and the rest of the
    # pipeline skipped, so they see the exact wording to reply to.
    exec_result = packet.tool_routing.execution_result if packet.tool_routing else None
    exec_output = (exec_result.output if exec_result else None) or {}
    if isinstance(exec_output, dict) and exec_output.get("pending_approval"):
        msg = exec_output.get("message", "Pending approval.")
        agent.session_manager.add_message(session_id, "assistant", msg)
        yield {"type": "token", "value": msg}
        yield {"type": "flush"}
        ts_write({"type": "kb_approval", "action": "prompted",
                  "kb_name": exec_output.get("kb_name"), "path": exec_output.get("path")},
                 session_id, source=source, destination_context=metadata)
        # The packet carries the parked action (action_id): gaia-web's Discord
        # bridge reads it to show the approval card and take the code.
        try:
            from gaia_common.protocols.cognition_packet import PacketState
            packet.status.state = PacketState.COMPLETED
            packet.response.candidate = msg
            yield {"type": "packet", "value": packet.to_serializable_dict()}
        except Exception:
            logger.warning("Could not emit the approval packet", exc_info=True)
        return packet, True

    if packet.tool_routing and packet.tool_routing.execution_status == ToolExecutionStatus.EXECUTED:
        logger.info("Tool executed successfully, continuing with enhanced context")
        # A drawing she made goes with her reply (gaia-web attaches pages).
        try:
            from gaia_core.utils.tool_images import picture_pages
            _sel = packet.tool_routing.selected_tool
            for _pg in picture_pages(_selected_name(packet) or "",
                                     str(((_sel.params if _sel else None) or {}).get("action", "")),
                                     exec_output):
                yield {"type": "page", "value": _pg}
        except Exception:
            logger.debug("sketch picture not passed on", exc_info=True)
        _keep_routed_search(agent, packet, user_input, session_id)
        ts_write({"type": "tool_routing", "stage": "continuing_with_result", "tool": _selected_name(packet)},
                 session_id, source=source, destination_context=metadata)
        # Write-class tools: a plain confirmation (the LLM hedged or
        # hallucinated after a successful write), and no narration after it.
        det = agent._deterministic_tool_narration(packet.tool_routing)
        if det is not None:
            agent.session_manager.add_message(session_id, "assistant", det)
            yield {"type": "token", "value": det}
            yield {"type": "flush"}
            ts_write({"type": "tool_routing", "stage": "deterministic_narration", "tool": _selected_name(packet)},
                     session_id, source=source, destination_context=metadata)
            return packet, True
    return packet, False


def _listen_closely(agent, packet, user_input: str, session_id: str) -> None:
    """7gl4: on a turn with audio, her hearing listens closely for the sounds
    the message names, or for the ones she chooses (only with a mind on the
    GPU to ask). Never fails the turn."""
    try:
        if not getattr(getattr(packet, "content", None), "audio_payloads", None):
            return
        from gaia_core.cognition import listen_closely
        gen = None
        from gaia_core.cognition.agent_core import _gpu_role
        role = _gpu_role()
        if role:
            from gaia_core.cognition.self_review import chat_generator
            gen = chat_generator(agent.model_pool, roles=("core",) if role == "lite" else ("prime",),
                                 max_tokens=120, temperature=0.0)
        listen_closely.run(packet, user_input, session_id, gen)
    except Exception:
        logger.warning("Listen closely failed (non-fatal)", exc_info=True)


def run(agent, plan, packet, user_input: str, session_id: str, source, metadata, intent_reading, asks_sp):
    """Generator; returns a Routed."""
    routed = Routed(packet=packet)
    _listen_closely(agent, packet, user_input, session_id)
    routed.lookup_recalled = earlier_lookup(agent, packet, user_input, session_id)
    # 496d/n89x: a turn not addressed to her (she chose to chime in on a chat
    # she overheard). No keyword fires a lookup ("search for it", a campaign
    # name); a lookup runs only when the message asks for one, and then only
    # a read-only pick gets past refuse_on_ambient in the routing loop.
    if not (metadata or {}).get("addressed_to_gaia", True):
        if routed.lookup_recalled:
            return routed
        from gaia_core.cognition.post_guard import chat_asks
        if not chat_asks(user_input):
            logger.info("Tool routing skipped: ambient turn, nothing asked for")
            return routed
        if skip_reason(routed, user_input, False, asks_sp, session_id, _history(agent, session_id)):
            return routed
        if in_project_channel(session_id):
            return routed
        decide = False
        if not agent._should_use_tool_routing(plan, user_input):
            decide = bool(agent._decide_every_turn(
                plan, user_input, intent_reading.minds if intent_reading is not None else None))
            if not decide:
                return routed
        routed.packet, routed.ended = yield from route_loop(
            agent, plan, packet, user_input, session_id, source, metadata, None, decide, False)
        return routed
    tr = packet.tool_routing
    if (asks_for_web(user_input) and not routed.lookup_recalled
            and not (tr and tr.execution_status == ToolExecutionStatus.EXECUTED)):
        routed.web_pre_executed = yield from web_pre_execute(agent, packet, user_input, session_id)

    change, entries = False, []
    if not routed.web_pre_executed and not routed.lookup_recalled:
        routed.campaign_pre_executed, change, entries = campaign_lookup(packet, user_input, session_id)

    # Something she said she'd do and decided to do now (owed_actions): her
    # selector runs, even in a project channel.
    from gaia_core.cognition import owed_actions
    owed = owed_actions.due(session_id, user_input)
    if owed:
        logger.info("Tool routing: she said she'd do %s(%s) for %s; her selector decides how",
                    owed.get("tool"), owed.get("action"), owed.get("asker"))
        routed.packet, routed.ended = yield from route_loop(
            agent, plan, packet, user_input, session_id, source, metadata, None, True, False)
        return routed
    reason = skip_reason(routed, user_input, change, asks_sp, session_id, _history(agent, session_id))
    if reason:
        logger.info("Tool routing skipped: %s", reason)
        return routed
    decide = False
    if not (change or agent._should_use_tool_routing(plan, user_input)):
        # aidw.1: no keyword fired; her selector decides whether this turn needs a lookup.
        # l474: not in a project's channel. There most messages are ideas, and
        # her selector looked them up: "It sounds like we are aiming at
        # Generation Ship" got a list of games by that name (#gamedev,
        # 2026-12-08). Asking her to look something up still routes.
        if in_project_channel(session_id):
            logger.info("Tool routing: project channel, no selector (l474)")
            return routed
        decide = bool(agent._decide_every_turn(
            plan, user_input, intent_reading.minds if intent_reading is not None else None))
        if not decide:
            return routed
    forced = _campaign_change_tool(agent, user_input, entries) if change else None
    routed.packet, routed.ended = yield from route_loop(
        agent, plan, packet, user_input, session_id, source, metadata, forced, decide, change)
    return routed
