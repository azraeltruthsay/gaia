"""The recitation pipeline.

When the classifier detects intent=recitation (only reachable for requests
naming a specific work, see _has_named_work_signal in nlu/intent_detection),
the text is taken from her memory palace or the web and streamed directly,
or she says she doesn't have it. Never generated: the weights hold how she
thinks, not the words of a poem (yx93). Follow-up questions about recited
content are "comprehension" and go through the normal pipeline.

Single retrieval path: _web_retrieve_for_recitation checks the palace, then
requires two sites to agree on the words (9n8z: the old path streamed the
first hit verbatim, and a poets.org lesson plan got recited as a poem).
"""
import logging
from typing import Generator, Optional

from gaia_common.utils.work_memory import asks_for_the_words, one_line_asked

logger = logging.getLogger("GAIA.AgentCore")


def recite(agent, plan, packet, user_input: str, recite_text: Optional[str],
           session_id: str) -> Generator[dict, None, bool]:
    """Yields the recitation and returns True when it answered the turn;
    returns False (plan.intent maybe moved to comprehension) otherwise."""
    if plan.intent == "recitation" and not asks_for_the_words(recite_text or user_input):
        # A question about a work, not a request for its words: she answers
        # it, with the work in hand if she knows it.
        logger.info("Recitation intent on a question about a work — treating as comprehension")
        plan.intent = "comprehension"
    if plan.intent != "recitation":
        return False
    question = recite_text or user_input
    logger.info("Recitation pipeline: fetching source material for '%s'", question[:80])
    try:
        doc = agent._web_retrieve_for_recitation(question, session_id)
    except Exception:
        logger.warning("Recitation pipeline failed", exc_info=True)
        doc = None
    if not doc and one_line_asked(question):
        # 6f1x: one famous line is a fact she can look up and check like any
        # other; "couldn't find two sources" for the first line of The Raven
        # was worse than answering it.
        logger.info("Recitation: no agreed text for a one-line question; answering it as a question")
        plan.intent = "comprehension"
        return False
    reply = agent._recitation_reply(question, doc)
    hers = agent._after_reading(user_input, reply, doc, session_id) if doc else ""
    logger.info("Recitation pipeline: direct streaming %d chars (source found: %s)", len(reply), bool(doc))
    yield {"type": "token", "value": reply}
    yield {"type": "flush"}
    if hers:
        # Her own sentence, a message apart from the words.
        yield {"type": "token", "value": hers}
        yield {"type": "flush"}
        reply = f"{reply}\n\n{hers}"
    # Finalize the packet and yield it for Discord/web consumers.
    import gaia_common.protocols.cognition_packet as cp
    packet.response.candidate = reply
    packet.response.confidence = 1.0 if doc else 0.0
    packet.status.state = cp.PacketState.COMPLETED
    agent.session_manager.add_message(session_id, "assistant", reply)
    # Enums as their values: to_dict() left them as objects, and main.py's
    # default=str wrote "PersonaRole.DEFAULT", which the Discord bridge
    # can't read back (2026-11-19).
    yield {"type": "packet", "value": packet.to_serializable_dict()}
    return True
