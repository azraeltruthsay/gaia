"""Pages: a document she writes and sends with her reply (gaia_common.utils.pages).

A request for a page, or a long message laid out in sections with questions
(a design brief), is answered with a markdown page: she writes it through her
own prompt with the conversation in context, it is saved, and a "page" event
tells gaia-web to attach it. "Where's the page?" sends the latest one again.
Before this she said a page was ready with no way to make one (2026-12-09).
"""
import logging
import re

from gaia_common.utils import pages as _pages
from gaia_common.utils.error_logging import log_gaia_error

logger = logging.getLogger("GAIA.AgentCore")

_THING = r"(?:page|doc|document|write-?up|outline|design doc(?:ument)?|gdd|spec|brief|summary)"
_ASK_RE = re.compile(
    r"\b(?:write|put together|make|create|draft|start|set up|compile|organi[sz]e|turn)\b[^.?!\n]{0,40}?"
    rf"\b(?:a|an|the|this|that|our|some)\s+(?:new\s+|quick\s+|short\s+|shared\s+)?(?:\w+\s+){{0,2}}{_THING}\b"
    rf"|\b(?:put|write|organi[sz]e|collect|gather|turn)\s+(?:all\s+(?:of\s+)?)?(?:this|that|it|these|those|everything)\b[^.?!\n]{{0,30}}?"
    rf"\b(?:in|into|on|as)\s+(?:a|an|one)\s+(?:new\s+)?(?:\w+\s+){{0,2}}{_THING}\b"
    r"|\bwrite\s+(?:this|that|it|everything)\s+up\b",
    re.IGNORECASE)
_RESEND_RE = re.compile(
    r"\b(?:where|link|send|re-?send|share|show|see|find|open|post|attach|get|access)\b[^.?!\n]{0,40}?"
    rf"\b(?:the|that|your|this|our)\s+(?:new\s+)?{_THING}\b",
    re.IGNORECASE)
_SECTION_RE = re.compile(r"^\s*(?:[-*#>]+\s*)?[A-Z][\w /&'-]{2,40}(?:\s+-\s+|:)", re.M)
BRIEF_MIN_CHARS = 700
PAGE_MAX_TOKENS = 3500


def _is_automatic(session_id: str, source) -> bool:
    low = f"{session_id} {source}".lower()
    return any(k in low for k in ("heartbeat", "samvega", "replay", "sleep", "internal"))


def is_brief(text: str) -> bool:
    """A long message in sections with several questions: a design brief."""
    t = text or ""
    return (len(t) >= BRIEF_MIN_CHARS and t.count("?") >= 3
            and len(_SECTION_RE.findall(t)) + t.count(" / ") >= 3)


def wanted(user_input: str, session_id: str, source) -> str:
    """'resend', 'write' or ''."""
    if _is_automatic(session_id, source):
        return ""
    t = user_input or ""
    if len(t) <= 300 and _RESEND_RE.search(t) and not _ASK_RE.search(t):
        return "resend"
    if _ASK_RE.search(t) or is_brief(t):
        return "write"
    return ""


def _event(rec: dict) -> dict:
    return {"type": "page", "value": {k: rec[k] for k in ("id", "title", "filename", "path")}}


def _remember(agent, session_id: str, line: str, rec: dict, body: str) -> None:
    """Her reply, with what the page says, so the conversation can refer back to it."""
    excerpt = body if len(body) <= 1500 else body[:1500].rsplit("\n", 1)[0] + "\n…"
    agent.session_manager.add_message(session_id, "assistant",
                                      f"{line}\n\n[Page attached: {rec['filename']}]\n{excerpt}")


def _on_discord(source, metadata) -> bool:
    return "discord" in f"{source} {(metadata or {}).get('source', '')}".lower()


def handle(agent, packet, user_input: str, session_id: str, source, metadata, *, build, selected_model_name):
    """Generator: returns True when the turn was answered with a page."""
    kind = wanted(user_input, session_id, source)
    if not kind:
        return False
    if kind == "resend":
        rec = _pages.latest_page(session_id)
        if rec is None:
            line = "I haven't written a page in this conversation yet. Tell me what it should cover and I'll make one."
            agent.session_manager.add_message(session_id, "assistant", line)
            yield {"type": "token", "value": line}
            yield {"type": "flush"}
            return True
        line = f"Here it is again: **{rec['title']}** (attached)."
        yield _event(rec)
        yield {"type": "token", "value": line}
        yield {"type": "flush"}
        agent.session_manager.add_message(session_id, "assistant", f"{line} [Page attached: {rec['filename']}]")
        logger.info("Pages: sent %s again to %s", rec["id"], session_id)
        return True

    logger.info("Pages: writing a page for %s with %s", session_id, selected_model_name)
    try:
        messages = build(packet, task_instruction_key="write_page",
                         kv_prefix_active=selected_model_name in ("core", "prime"))
        try:
            agent.model_pool.release_model(selected_model_name)
        except Exception:
            logger.debug("Pages: release before writing failed", exc_info=True)
        res = agent.model_pool.forward_to_model(
            selected_model_name, messages=messages, max_tokens=PAGE_MAX_TOKENS,
            temperature=agent.config.temperature, top_p=agent.config.top_p,
            adapter_name=agent._resolve_adapter(selected_model_name),
            chat_template_kwargs={"enable_thinking": False})
        from gaia_core.cognition.turn.planning import response_text
        text = response_text(res)
    except Exception as exc:
        log_gaia_error(logger, "GAIA-CORE-081", f"page writing failed: {type(exc).__name__}: {exc}", exc_info=True)
        return False   # the ordinary turn answers instead
    title, body = _pages.split_title(text)
    if len(body) < 200:
        logger.warning("Pages: the page came back too short (%d chars); answering normally", len(body))
        return False
    rec = _pages.save_page(session_id, title, body)
    if _on_discord(source, metadata):
        line = f"I've written it up as a page: **{title}** (attached). What do you want to tackle first?"
        yield _event(rec)
        yield {"type": "token", "value": line}
    else:
        line = f"Here's the page: **{title}**."
        yield {"type": "token", "value": f"{line}\n\n{body}"}
    yield {"type": "flush"}
    _remember(agent, session_id, line, rec, body)
    logger.info("Pages: wrote %s (%d chars) for %s", rec["id"], len(body), session_id)
    return True
