"""Semantic probe: pre-cognition vector lookup.

Runs BEFORE persona selection. Extracts interesting phrases from the user
input, probes all vector collections, and the hits drive persona/KB
selection (context-driven rather than keyword-gated). Names that belong to
the conversation (people in it, campaign entries) are passed as own_names so
they are never sent to the web.
"""
import logging
from typing import List, Optional, Tuple

from gaia_common.utils.thoughtstream import write as ts_write
from gaia_core.cognition.semantic_probe import run_semantic_probe

logger = logging.getLogger("GAIA.AgentCore")


def own_names(agent, user_input: str, session_id: str) -> List[str]:
    """Names that are the conversation's own: never looked up on the web."""
    names: List[str] = []
    try:
        from gaia_core.cognition.nlu.intent_detection import own_names as _own_names_of
        names = _own_names_of(agent.session_manager.get_history(session_id), user_input)
    except Exception:
        names = []
    try:
        # Names of entries in the D&D campaign are theirs too: not the web's.
        from gaia_core.cognition.campaign_scope import campaign_names_in
        names += [n for n in campaign_names_in(user_input) if n not in names]
    except Exception:
        logger.debug("campaign names skipped", exc_info=True)
    return names


def probe(agent, user_input: str, session_id: str, source, metadata) -> Tuple[Optional[object], List[str]]:
    """(probe_result or None, own_names)."""
    probe_result = None
    names: List[str] = []
    from gaia_core.cognition.turn.tool_routing import in_project_channel
    if in_project_channel(session_id):
        # l474: her knowledge bases are about her (architecture, code); in a
        # project's channel "tier 7" matched her "Tiers of Knowledge" doc, two
        # of her own documents crowded the conversation and the project record
        # out of the prompt, and she invented the game's lore (2026-12-09).
        logger.info("SemanticProbe: skipped in a project channel (l474)")
        return None, names
    try:
        kb_config = agent.config.constants.get("KNOWLEDGE_BASES", {})
        names = own_names(agent, user_input, session_id)
        probe_result = run_semantic_probe(
            user_input=user_input,
            knowledge_bases=kb_config,
            session_id=session_id,
            own_names=names,
        )
        if probe_result and probe_result.has_hits:
            logger.info(
                "SemanticProbe: %d hits, primary=%s, supplemental=%s (%.1fms)",
                len(probe_result.hits),
                probe_result.primary_collection,
                probe_result.supplemental_collections,
                probe_result.probe_time_ms,
            )
            ts_write({
                "type": "semantic_probe",
                "metrics": probe_result.to_metrics_dict(),
                "phrases": probe_result.phrases_tested,
                "hit_details": [
                    {"phrase": h.phrase, "collection": h.collection,
                     "similarity": round(h.similarity, 4), "filename": h.filename}
                    for h in probe_result.hits
                ],
            }, session_id, source=source, destination_context=metadata)
        else:
            ts_write({
                "type": "semantic_probe",
                "metrics": probe_result.to_metrics_dict() if probe_result else {"skipped": True},
            }, session_id, source=source, destination_context=metadata)
            logger.debug("SemanticProbe: no hits")
    except Exception:
        logger.debug("SemanticProbe: probe failed, falling back to keyword routing", exc_info=True)
    return probe_result, names
