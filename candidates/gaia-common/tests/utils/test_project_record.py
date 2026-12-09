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


def test_related_items_are_added_after_the_rest(tmp_path, monkeypatch):
    from gaia_common.utils import project_record as R
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "project.json").write_text('{"title": "G", "channels": []}')
    words = ["alchemy", "bears", "cabins", "druids", "erosion", "fishing", "goblins", "harvest", "insects",
             "jungle", "kites", "lanterns", "mushrooms", "nomads", "orchards", "pirates", "quarries", "rivers",
             "spirits", "thing0"]
    for w in words:
        R.add("g", "idea", f"{w} everywhere", by="Sam")
    R.add("g", "decided", "Godot is the engine", by="Lee")
    seen = []

    def more(rest):
        seen.extend(i["text"] for i in rest)
        return [i for i in rest if "alchemy" in i["text"]]
    out = R.block("g", more=more)
    assert "Also on record, related to what was just said:\n- idea: alchemy everywhere (Sam)" in out
    assert "Godot is the engine" not in seen and len(seen) == 5   # only what wasn't shown
    assert "Also on record" not in R.block("g", more=lambda rest: [])


def test_the_full_record_for_the_palace(tmp_path, monkeypatch):
    from gaia_common.utils import palace_library
    from gaia_common.utils import project_record as R
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "project.json").write_text('{"title": "The game", "about": "Their game.", "channels": []}')
    R.add("g", "idea", "Spirits run the tribes", by="Sam", quote="what if the spirits ran the tribes")
    q = R.add("g", "question", "Pixel art or 3D?", by="Lee")
    R.add("g", "idea", "Alchemy factory", by="Sam")
    R.set_status("g", q["id"], "answered", note='Lee: "pixel art for sure"')
    docs = palace_library.GENERATORS["project_records"]()
    text = docs["g.md"]
    assert text.startswith("# The game: the project record")
    assert '- Spirits run the tribes (Sam)\n  said: "what if the spirits ran the tribes"' in text
    assert "## Answered or settled (1)" in text and "pixel art for sure" in text
    assert "g.md: The game" in docs["_index.md"]
