"""RAG: retrieve documents for the packet's knowledge base, then the epistemic gate.

If the semantic probe already found two or more hits in the same collection,
they seed the context and the MCP query is skipped (Phase 4 dedup). When
retrieval finds nothing, knowledge acquisition runs; if the knowledge base
still has nothing and her confidence is low, the epistemic gate answers
honestly instead of generating (prevents fabrication).
"""
import logging
from typing import Optional, Tuple

import gaia_core.utils.mcp_client as mcp_client
from gaia_common.protocols.cognition_packet import DataField
from gaia_common.utils.error_logging import log_gaia_error

logger = logging.getLogger("GAIA.AgentCore")


def knowledge_base_of(packet) -> Optional[str]:
    for field in packet.content.data_fields:
        if field.key == 'knowledge_base_name':
            return field.value
    return None


def _probe_seed(probe_result, knowledge_base_name: str) -> list:
    """The probe's hits in this collection as seed documents (one per file), or []."""
    if not (probe_result and probe_result.has_hits):
        return []
    hits = [h for h in probe_result.hits if h.collection == knowledge_base_name]
    if len(hits) < 2:
        return []
    seed_docs, seen_files = [], set()
    for h in hits:
        # Dedup by filename to avoid repeat chunks from the same doc
        if h.filename not in seen_files:
            seen_files.add(h.filename)
            seed_docs.append({
                "text": h.chunk_text,
                "filename": h.filename,
                "score": h.similarity,
                "source": "semantic_probe",
            })
    return seed_docs


def retrieve(agent, packet, probe_result) -> Tuple[object, Optional[str]]:
    """(packet, knowledge_base_name). The packet may be replaced by knowledge acquisition."""
    log = agent.logger
    knowledge_base_name = None
    try:
        knowledge_base_name = knowledge_base_of(packet)
        if knowledge_base_name:
            seed_docs = _probe_seed(probe_result, knowledge_base_name)
            if seed_docs:
                packet.content.data_fields.append(
                    DataField(key='retrieved_documents', value=seed_docs, type='list'))
                log.info(f"RAG dedup: using {len(seed_docs)} probe hits as seed context "
                         f"for '{knowledge_base_name}' (skipped MCP query)")
            else:
                log.info(f"Performing RAG query on knowledge base: {knowledge_base_name}")
                retrieved_docs = mcp_client.embedding_query(
                    packet.content.original_prompt,
                    top_k=3,
                    knowledge_base_name=knowledge_base_name,
                )
                if retrieved_docs and retrieved_docs.get("ok"):
                    docs = retrieved_docs.get("results", [])
                    if docs:
                        packet.content.data_fields.append(
                            DataField(key='retrieved_documents', value=docs, type='list'))
                        log.info(f"Retrieved {len(docs)} documents from '{knowledge_base_name}'.")
                    else:
                        packet.content.data_fields.append(
                            DataField(key='rag_no_results', value=True, type='bool'))
                        log.warning(f"RAG query returned no documents from '{knowledge_base_name}' "
                                    "- epistemic uncertainty flagged.")
                else:
                    error_msg = retrieved_docs.get("error", "Unknown error") if retrieved_docs else "No response"
                    log.warning(f"RAG query failed for '{knowledge_base_name}': {error_msg}")
                    packet.content.data_fields.append(
                        DataField(key='rag_no_results', value=True, type='bool'))
        else:
            log.info("No knowledge_base_name specified in the packet; skipping RAG query.")
    except Exception as e:
        log_gaia_error(log, "GAIA-CORE-045", str(e), exc_info=True)

    # If RAG query returns no results, attempt to find and embed the knowledge
    if any(df.key == 'rag_no_results' and df.value for df in packet.content.data_fields):
        packet = agent._knowledge_acquisition_workflow(packet)
    return packet, knowledge_base_name


def epistemic_gate(agent, packet, knowledge_base_name, user_input: str,
                   selected_model_name: str, session_id: str):
    """Generator: yields an honest no-knowledge reply and returns True if the turn ends here."""
    rag_no_results_flag = any(
        getattr(df, 'key', '') == 'rag_no_results' and getattr(df, 'value', False)
        for df in getattr(packet.content, 'data_fields', []) or []
    )
    if not (rag_no_results_flag and knowledge_base_name):
        return False
    eg_config = agent.config.constants.get("EPISTEMIC_GUARDRAILS", {})
    if not eg_config.get("pre_generation_gate", True):
        return False
    agent.logger.info("Epistemic gate: RAG returned no results for domain query — checking confidence")
    try:
        conf_result = agent.assess_task_confidence(
            "domain_query", user_input, selected_model_name, session_id)
        conf_threshold = eg_config.get("confidence_threshold", 0.5)
        conf_score = conf_result.get("confidence_score", 1.0)
        if conf_score < conf_threshold:
            alt = conf_result.get("alternative_offer",
                                  "I can try to answer from general knowledge, but I may not be accurate.")
            honest_response = (
                f"I don't have specific information about that in my knowledge base. "
                f"{alt}"
            )
            _header = agent._build_response_header(selected_model_name, packet, None, None, None)
            agent.session_manager.add_message(session_id, "assistant", honest_response)
            yield {"type": "token", "value": _header + honest_response}
            return True
    except Exception:
        agent.logger.debug("Epistemic gate confidence check failed; proceeding with generation", exc_info=True)
    return False
