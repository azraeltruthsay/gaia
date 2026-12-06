"""After the debate: repetition and triage markers out, the post-debate
confidence gate, and a retry when the reply was only <think> reasoning."""
import logging

import regex as re

from gaia_common.protocols.cognition_packet import PacketState
from gaia_core.utils.output_router import _strip_think_tags_robust as strip_think_tags

logger = logging.getLogger("GAIA.AgentCore")

# Internal routing signals from triage that must never reach the person.
# Only the uppercase labels: matched case-blind, "a complex topic" went out
# as "a topic" (2026-12-06).
TRIAGE_MARKERS = ["ESCALATE", "SIMPLE", "COMPLEX"]
_TRIAGE_RE = re.compile(r'\b(?:' + "|".join(TRIAGE_MARKERS) + r')\b[.,;:\s]*')

_THINK_RE = re.compile(r'<(?:think|thinking)>(.*?)</(?:think|thinking)>', re.DOTALL)

RETRY_INSTRUCTION = (
    "Your previous response contained only internal reasoning "
    "without a visible answer. Please respond directly to the "
    "user's last message. Do NOT use <think> tags. "
    "Do NOT reference or cite any files or file paths. "
    "Do NOT invent sources. If you don't know something, "
    "say so honestly. Provide a concise, helpful answer."
)


def strip_triage(text: str) -> str:
    return _TRIAGE_RE.sub('', text).strip() if _TRIAGE_RE.search(text) else text


def confidence_gate(agent, text: str, user_input: str, selected_model_name: str):
    """Generator: a hedged reply ("I can search the web") is grounded and
    regenerated, streamed as a replacement. Returns the text."""
    try:
        conf = agent._assess_confidence(text, user_input)
        if conf["needs_grounding"]:
            logger.info("Post-debate confidence gate: %s — auto-grounding", conf["reason"])
            grounded = agent._ground_and_regenerate(selected_model_name, user_input, text, conf["reason"])
            if grounded and grounded != text:
                yield {"type": "token", "value": "\n\n" + grounded}
                yield {"type": "flush"}
                return grounded
    except Exception:
        logger.debug("Post-debate confidence gate failed (non-blocking)", exc_info=True)
    return text


def _clear_abort(packet) -> None:
    """The circuit breaker set ABORTED to stop the first generation; the retry
    gets a clean slate so route_output doesn't reject it."""
    if packet.status.state != PacketState.ABORTED:
        return
    logger.info("AgentCore: Resetting packet state from ABORTED → PROCESSING for think-tag retry")
    packet.status.state = PacketState.PROCESSING
    packet.status.next_steps = [s for s in packet.status.next_steps
                                if "Loop detected" not in s and "Observer interruption" not in s]
    packet.status.observer_trace = [s for s in packet.status.observer_trace
                                    if "LOOP_BLOCK" not in s and "STREAM_INTERRUPT" not in s]


def _reply_text(result) -> str:
    if not isinstance(result, dict):
        return ""
    choices = result.get("choices", [])
    if not choices:
        return ""
    return choices[0].get("message", {}).get("content", "") or choices[0].get("text", "")


def think_only_retry(agent, packet, text: str, messages, selected_model_name: str) -> str:
    """A reply that was only <think> reasoning is retried once with an explicit
    instruction; failing that, the reasoning itself is the reply."""
    if not (text.strip() and not strip_think_tags(text).strip()):
        return text
    logger.warning("AgentCore: Response was think-tags only (%d chars). "
                   "Retrying with explicit no-thinking instruction.", len(text))
    _clear_abort(packet)
    m = _THINK_RE.search(text)
    reasoning = m.group(1).strip()[:500] if m else ""
    instruction = RETRY_INSTRUCTION
    if reasoning:
        instruction += f"\n\nYour reasoning was: {reasoning}\n\nNow turn that reasoning into a direct response."
    fallback = ("Based on my analysis: " + reasoning) if reasoning else text
    cfg = agent.config
    try:
        result = agent.model_pool.forward_to_model(
            selected_model_name, messages=list(messages) + [{"role": "user", "content": instruction}],
            max_tokens=cfg.max_tokens, temperature=max(cfg.temperature - 0.1, 0.1), top_p=cfg.top_p,
            adapter_name=agent._resolve_adapter(selected_model_name))
        retry = strip_think_tags(_reply_text(result)).strip()
        if retry:
            logger.info("AgentCore: Think-tag retry succeeded (%d chars)", len(retry))
            return retry
        logger.warning("AgentCore: Think-tag retry also empty; using reasoning as fallback.")
    except Exception:
        logger.exception("AgentCore: Think-tag retry failed; using reasoning as fallback.")
    return fallback


def finish(agent, packet, text: str, user_input: str, messages, selected_model_name: str):
    """Generator: the finished reply text."""
    text = strip_triage(agent._suppress_repetition(text))
    text = yield from confidence_gate(agent, text, user_input, selected_model_name)
    logger.info(f"Full LLM response before routing: {text}")
    return think_only_retry(agent, packet, text, messages, selected_model_name)
