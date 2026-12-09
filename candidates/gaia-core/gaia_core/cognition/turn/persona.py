"""Persona and knowledge-base selection: probe-driven, with a keyword/embed
fallback, and a persona kept from earlier in the conversation."""
import logging
from datetime import datetime, timezone
from typing import Optional, Tuple

from gaia_core.behavior.persona_switcher import get_persona_for_knowledge_base, get_persona_for_request

logger = logging.getLogger("GAIA.AgentCore")


def select(agent, user_input: str, session_id: str, probe_result) -> Tuple[Optional[str], Optional[str]]:
    """(persona_name, knowledge_base_name)."""
    from gaia_core.cognition.turn.tool_routing import in_project_channel
    if in_project_channel(session_id):
        # l474: no knowledge base of hers in a project's channel (see semantic_probe).
        logger.info("Persona selection: project channel: persona=dev, kb=None (l474)")
        return "dev", None
    if probe_result and probe_result.primary_collection:
        # Probe found a dominant domain: adopt that persona (or the default one with the KB)
        knowledge_base_name = probe_result.primary_collection
        persona_name = get_persona_for_knowledge_base(knowledge_base_name) or "dev"
        logger.info("Persona selection (probe-driven): persona=%s, kb=%s", persona_name, knowledge_base_name)
    else:
        # The embed model widens the net for paraphrases that trip no keyword.
        embed = None
        try:
            embed = agent.model_pool.get_embed_model(timeout=0, lazy_load=True)
        except Exception:
            pass
        persona_name, knowledge_base_name = get_persona_for_request(
            user_input, embed_model=embed, config=agent.config)
        logger.info("Persona selection (keyword/embed fallback): persona=%s, kb=%s",
                    persona_name, knowledge_base_name)
        if not knowledge_base_name:
            try:
                from gaia_core.behavior.persona_switcher import sticky_persona
                kept = sticky_persona(
                    agent.session_manager.get_session_meta(session_id, "kb_persona"),
                    user_input, embed_model=embed, config=agent.config)
                if kept:
                    persona_name, knowledge_base_name = kept
                    logger.info("Persona kept from this conversation: persona=%s, kb=%s",
                                persona_name, knowledge_base_name)
            except Exception:
                logger.debug("sticky persona lookup failed", exc_info=True)
    if knowledge_base_name and persona_name and persona_name != "dev":
        try:
            agent.session_manager.set_session_meta(session_id, "kb_persona", {
                "persona": persona_name, "kb": knowledge_base_name,
                "at": datetime.now(timezone.utc).isoformat()})
        except Exception:
            logger.debug("could not note the kb persona", exc_info=True)
    return persona_name, knowledge_base_name
