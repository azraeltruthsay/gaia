"""Filing an attachment is automatic: only a real save is said (2027-01-02)."""
from gaia_common.utils.tool_call_parser import ToolCallParser

from gaia_core.cognition import knowledge_ingestion as ki
from gaia_core.cognition.turn.ingestion import _attachment_reply


def test_a_write_waiting_for_approval_is_not_saved(monkeypatch):
    monkeypatch.setattr(ki, "write_and_embed", lambda *a, **k: {
        "ok": False, "path": "/knowledge/x.md", "embed_ok": False, "error": "'write_file' requires human approval"})
    monkeypatch.setattr(ki, "check_dedup", lambda *a, **k: None)
    r = ki.run_attachment_ingestion(filename="palette.svg", text_content="SVG drawing, 4 shapes.\n" * 40,
                                    user_hint="a palette")
    assert r["action"] == "not_saved" and "approval" in r["error"]
    assert _attachment_reply("palette.svg", r) is None


def test_a_real_save_is_said():
    msg = _attachment_reply("notes.md", {"action": "saved", "path": "/knowledge/x.md", "kb_name": "general",
                                         "category": "notes", "embed_ok": True})
    assert msg.startswith("I've saved **notes.md**") and "indexed" in msg


def test_the_parser_holds_back_a_tail_until_drained():
    # main.py drains this before her inner-voice trace (the splice of 2027-01-02).
    p = ToolCallParser()
    shown = "".join(e.text for e in p.feed("to your **general** knowledge base (character).") if e.text)
    assert shown + p.drain() == "to your **general** knowledge base (character)."
