"""l474 (#gamedev 2026-12-09): two of her own documents pushed the conversation
and the project record out of the prompt, and she invented the game's lore."""
import json

import pytest

from gaia_core.cognition.turn import persona, semantic_probe
from gaia_core.models.vllm_remote_model import VLLMRemoteModel

SID = "discord_channel_100000000000000789"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "project.json").write_text(json.dumps({"title": "The game", "channels": [SID]}))


def _model(window):
    m = VLLMRemoteModel.__new__(VLLMRemoteModel)
    m.max_model_len = window
    return m


def _prompt(doc_chars):
    return [
        {"role": "system", "content": "IDENTITY " * 200 + "DOC " * (doc_chars // 4)},
        {"role": "system", "content": "[Project: The game] decided: Godot"},
        {"role": "user", "content": "old turn " * 50},
        {"role": "assistant", "content": "old reply " * 50},
        {"role": "user", "content": "recent turn"},
        {"role": "assistant", "content": "recent reply"},
        {"role": "user", "content": "is tier 7 humans?"},
    ]


def test_documents_go_before_the_conversation():
    out = _model(4000)._truncate_messages_to_fit(_prompt(16000), reserved_output=500)
    assert [m["content"][:12] for m in out[1:]] == [
        "[Project: Th", "old turn old", "old reply ol", "recent turn", "recent reply", "is tier 7 hu"]
    assert out[0]["content"].startswith("IDENTITY")
    assert out[0]["content"].endswith("[...truncated to fit context window]")


def test_then_oldest_turns_then_notes_and_never_the_question():
    out = _model(2300)._truncate_messages_to_fit(_prompt(16000), reserved_output=200)
    texts = [m["content"] for m in out]
    assert texts[-1] == "is tier 7 humans?"
    assert "recent reply" in texts and not any(t.startswith("old turn") for t in texts)
    assert any(t.startswith("[Project") for t in texts)


def test_a_prompt_that_fits_is_untouched():
    msgs = _prompt(100)
    assert _model(8192)._truncate_messages_to_fit(msgs, reserved_output=256) is msgs


def test_no_knowledge_base_of_hers_in_a_project_channel(project):
    assert persona.select(None, "is tier 7 humans?", SID, None) == ("dev", None)
    assert semantic_probe.probe(None, "is tier 7 humans?", SID, "discord", {}) == (None, [])
