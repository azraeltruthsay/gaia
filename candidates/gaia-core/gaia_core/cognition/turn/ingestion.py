"""Knowledge and attachment ingestion.

Knowledge: an explicit save ("remember this", "save this about X") is written
and answered at once, ending the turn. A long D&D info dump is tagged with an
offer to save (nothing written yet); a short update to a known entity brings
its document into the context with a hint to gather the changes first.

Attachments: she reads each text attachment (a long one: the opening now,
the rest in the background) and it is filed in a knowledge base. Images go to
the multimodal model through the prompt builder instead.
"""
import logging
from typing import Optional

from gaia_common.protocols.cognition_packet import DataField
from gaia_common.utils.error_logging import log_gaia_error
from gaia_core.cognition import long_read
from gaia_core.cognition.knowledge_ingestion import (
    run_attachment_ingestion, run_auto_detect, run_explicit_save, run_update_detect)

logger = logging.getLogger("GAIA.AgentCore")


def knowledge_base_for_save(user_input: str, knowledge_base_name: Optional[str]) -> Optional[str]:
    """With no KB selected, an explicit save command still files into 'general'."""
    if knowledge_base_name:
        return knowledge_base_name
    from gaia_core.cognition.knowledge_ingestion import detect_save_command
    if detect_save_command(user_input):
        logger.info("No KB selected but explicit save command detected; using default KB 'general'")
        return "general"
    return knowledge_base_name


def save_reply(save_result: dict) -> str:
    if save_result.get("action") == "dedup_blocked":
        existing = save_result["existing_doc"]
        return (
            f"I found an existing document that closely matches this information "
            f"(similarity: {existing['similarity']:.0%}): **{existing['title']}**. "
            f"No duplicate was created. If this is genuinely new information, "
            f"please rephrase or add distinguishing details."
        )
    if save_result.get("ok"):
        reply = (f"Acknowledged. I've documented '{save_result['subject']}' "
                 f"to `{save_result['path']}`.")
        if save_result.get("embed_ok"):
            reply += " It's now indexed for future retrieval."
        return reply
    return (
        f"I tried to save that information but encountered an issue: "
        f"{save_result.get('error', 'unknown error')}. "
        f"The MCP write_file tool may require approval."
    )


def _update_hint(entity: str, signal: str, has_doc: bool) -> str:
    return (
        f"The user indicated that '{entity}' has been updated: {signal}. "
        + (
            "An existing document for this entity is in the Retrieved Documents above. "
            "Your task:\n"
            "1. Acknowledge the update conversationally.\n"
            "2. Examine the existing document to identify affected fields.\n"
            "3. Use D&D 5e knowledge to reason about cascading changes "
            "(HP, spell slots, features, proficiency, ability scores, etc.).\n"
            "4. Ask targeted follow-up questions about anything ambiguous.\n"
            "5. Offer to update the documentation with confirmed changes.\n"
            "Do NOT write the update yet — gather information first."
            if has_doc else
            "No existing document found. Acknowledge, ask questions, "
            "and offer to create documentation for this entity."
        )
    )


def _ensure_retrieved(packet, existing_doc: dict) -> None:
    """Put the entity's document in retrieved_documents unless it is already there."""
    already_in = False
    for df in packet.content.data_fields:
        if df.key == 'retrieved_documents':
            for d in (df.value or []):
                if d.get("source") == existing_doc.get("source"):
                    already_in = True
            if not already_in:
                df.value.append(existing_doc)
            break
    else:
        packet.content.data_fields.append(
            DataField(key='retrieved_documents', value=[existing_doc], type='list'))


def knowledge(agent, packet, knowledge_base_name: Optional[str], user_input: str, session_id: str):
    """Generator: returns True when an explicit save answered and the turn ends."""
    if not knowledge_base_name:
        return False
    # 1. Explicit save: "save this about X", "remember this", legacy DOCUMENT
    save_result = run_explicit_save(user_input, knowledge_base_name)
    if save_result:
        reply = save_reply(save_result)
        yield {"type": "token", "value": reply}
        # rlx8: this reply was never added to the session, so the history held
        # two user turns in a row ("Remember this: my favorite color is
        # cerulean." / "What is my favorite color?") and Core read the second
        # as about herself.
        try:
            agent.session_manager.add_message(session_id, "assistant", reply)
        except Exception:
            agent.logger.warning("Explicit save: could not record the reply in session %s",
                                 session_id, exc_info=True)
        return True

    # 2. Auto-detect: long D&D info dump → offer to save (don't write yet)
    auto_classification = run_auto_detect(user_input, knowledge_base_name)
    if auto_classification:
        packet.content.data_fields.append(DataField(
            key='knowledge_ingestion_offer', value=auto_classification, type='json'))
        agent.logger.info(f"Knowledge ingestion offer tagged: category={auto_classification['category']}")
        return False

    # 3. Knowledge update detect: short casual updates to existing entities
    update_info = run_update_detect(user_input, knowledge_base_name)
    if update_info:
        existing_doc = update_info.get("existing_doc")
        if existing_doc:
            _ensure_retrieved(packet, existing_doc)
        packet.content.data_fields.append(
            DataField(key='knowledge_update_detected', value=update_info, type='json'))
        entity = update_info["entity"]
        hint = _update_hint(entity, update_info["update_signal"], existing_doc is not None)
        packet.content.data_fields.append(DataField(key='system_hint', value=hint, type='string'))
        agent.logger.info(f"Knowledge update tagged + hint injected: entity={entity}")
    return False


def _attachment_reply(name: str, result: dict) -> Optional[str]:
    if result.get("action") == "saved" and result.get("path"):
        msg = f"I've saved **{name}** to your **{result['kb_name']}** knowledge base ({result['category']})."
        if result.get("embed_ok"):
            msg += " It's now indexed for retrieval."
        return msg
    if result.get("action") == "dedup_blocked":
        existing = result.get("existing_doc", {})
        return (f"**{name}** appears to already exist in the "
                f"**{result['kb_name']}** knowledge base "
                f"(similarity: {existing.get('similarity', 0):.0%}). "
                f"No duplicate was created.")
    # Filing an attachment is automatic, not something she chose: a write
    # that failed or waits for approval is logged, not said (2027-01-02).
    if result.get("action") == "not_saved":
        logger.info("Attachment '%s' not filed in %s: %s", name, result.get("kb_name"), result.get("error"))
    return None


def attachments(agent, packet, user_input: str, session_id: str):
    """Generator: returns True when the message was only attachments she couldn't read."""
    if not packet.content.attachments:
        return False
    read_files = 0
    for att in packet.content.attachments:
        if (att.mime or "").startswith("image/"):
            continue
        # Its text: the data field, the extracted text saved beside the file,
        # or the text file itself (long_read.file_text)
        att_text = long_read.file_text(att, packet.content.data_fields)
        if not att_text:
            agent.logger.info("Attachment '%s' has no extracted text — skipping ingestion", att.name)
            continue

        # She reads the file (2026-11-19: its text never reached her turn).
        try:
            packet.content.original_prompt = (packet.content.original_prompt or "") + \
                long_read.reading_block(att.name, att_text)
            read_files += 1
            if len(att_text) > long_read.LONG_CHARS:
                from gaia_core.cognition.self_review import chat_generator
                sm, sid = agent.session_manager, session_id
                long_read.start(
                    sid, att.name, att_text, user_input,
                    said=lambda: next((m.get("content", "") for m in reversed(sm.get_history(sid))
                                       if m.get("role") == "assistant"), ""),
                    generate=chat_generator(agent.model_pool, max_tokens=600),
                    record=lambda text: sm.add_message(sid, "assistant", text))
        except Exception:
            agent.logger.warning("long_read: could not read %s", att.name, exc_info=True)

        try:
            result = run_attachment_ingestion(filename=att.name, text_content=att_text, user_hint=user_input)
            msg = _attachment_reply(att.name, result)
            if msg:
                yield {"type": "token", "value": msg}
        except Exception as e:
            log_gaia_error(agent.logger, "GAIA-CORE-079", f"file={att.name} error={e}", exc_info=True)
            yield {"type": "token", "value": f"**[GAIA-CORE-079]** Failed to process attachment **{att.name}**: {e}"}

    # If the message was ONLY attachments she couldn't read, we're done
    return bool(user_input.startswith("[Attached:") and not read_files)
