"""2fmh: the record is kept from the conversation, checked against it."""
import json

import pytest

from gaia_core.cognition import project_notes as N
from gaia_common.utils import project_record as R

SID = "discord_channel_100000000000000456"


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path / "palace"))
    d = tmp_path / "projects" / "game"
    d.mkdir(parents=True)
    (d / "project.json").write_text(json.dumps({"title": "G", "channels": [SID]}))
    from gaia_common.utils.conversation_memory import HEARD_REPLY, ConversationMemory
    m = ConversationMemory()
    m.record_exchange(SID, "Sam: what if the factory ran on alchemy instead of mining?", HEARD_REPLY,
                      ts="2026-12-08T21:00:00+00:00")
    m.record_exchange(SID, "Lee: ok we're using Godot for sure", "Great, Godot it is. Let's go with 3D too.",
                      ts="2026-12-08T21:01:00+00:00")
    return "game"


def test_messages_numbered_with_speakers(proj):
    msgs = N.new_messages(proj, R.projects()[proj], "")
    assert [(m["n"], m["by"]) for m in msgs] == [(1, "Sam"), (2, "Lee"), (3, "GAIA")]


def test_kept_only_when_quoted_and_decisions_only_from_people(proj):
    msgs = N.new_messages(proj, R.projects()[proj], "")
    out = ("IDEA | 1 | the factory ran on alchemy | An alchemy factory\n"
           "IDEA | 1 | words nobody said here | Invented\n"
           "DECIDED | 2 | we're using Godot for sure | Godot is the engine\n"
           "DECIDED | 3 | Let's go with 3D too | 3D\n"
           "QUESTION | 9 | anything at all | Out of range")
    items = N.parse(out, msgs)
    assert [(i["kind"], i["text"], i["by"]) for i in items] == [
        ("idea", "An alchemy factory", "Sam"), ("decided", "Godot is the engine", "Lee"), ("idea", "3D", "GAIA")]


def test_run_keeps_items_and_moves_on(proj):
    calls = []

    def gen(messages):
        calls.append(messages)
        return "IDEA | 1 | the factory ran on alchemy | An alchemy factory"
    assert N.run_project(proj, R.projects()[proj], gen)["added"] == 1
    assert R.items(proj)[0]["text"] == "An alchemy factory"
    assert N.run_project(proj, R.projects()[proj], gen)["messages"] == 0
    assert len(calls) == 1


def test_project_block_in_prompt(proj):
    from gaia_core.utils.prompt_builder import project_block_for
    R.add(proj, "decided", "Godot", by="Lee")
    assert "Decided:\n- Godot (Lee)" in project_block_for(SID)
    assert project_block_for("discord_channel_9") == ""
