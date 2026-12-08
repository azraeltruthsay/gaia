"""2fmh: a project's record shown to her in its channels."""
import json

import pytest

from gaia_common.utils import project_record as R


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))
    (tmp_path / "game").mkdir()
    (tmp_path / "game" / "project.json").write_text(json.dumps(
        {"title": "The game", "about": "A game they are designing.", "channels": ["discord_channel_1"]}))
    return "game"


def test_bound_channel(proj):
    assert R.project_for_session("discord_channel_1") == proj
    assert R.project_for_session("discord_channel_2") is None


def test_block_and_repeats(proj):
    R.add(proj, "decided", "Godot 4 for the engine", by="Sam")
    R.add(proj, "idea", "A factory that runs on alchemy", by="Lee")
    R.add(proj, "idea", "a factory that runs on alchemy!", by="Sam")
    R.add(proj, "question", "2D or 3D?", by="Lee")
    its = R.items(proj)
    assert len(its) == 3 and its[1]["count"] == 2 and its[1]["also_by"] == ["Sam"]
    b = R.block(proj)
    assert b.startswith("[Project: The game]\nA game they are designing.")
    assert "Decided:\n- Godot 4 for the engine (Sam)" in b
    assert "- A factory that runs on alchemy (Lee, Sam)" in b and "Open questions:\n- 2D or 3D? (Lee)" in b
    assert R.add(proj, "rumour", "x") is None


def test_answered_and_dropped_not_shown(proj):
    q = R.add(proj, "question", "2D or 3D?")
    i = R.add(proj, "idea", "Moving castle")
    R.set_status(proj, q["id"], "answered")
    R.set_status(proj, i["id"], "dropped")
    assert R.block(proj) == "[Project: The game]\nA game they are designing."
