"""Pages she writes: saved, found again, kept to their folder; false claims caught."""
from gaia_common.utils import pages as P

BRIEF = "# Meadow Builder: Early Game\n\n## Starting buildings\n- Oak tree\n- Bees\n\n## Open questions\n- Tile size?\n"


def test_split_title_takes_the_heading_and_unwraps_fences():
    title, body = P.split_title("<think>plan</think>```markdown\n" + BRIEF + "```")
    assert title == "Meadow Builder: Early Game"
    assert body.startswith("# Meadow Builder") and "<think>" not in body and "```" not in body


def test_split_title_without_a_heading_makes_one():
    title, body = P.split_title("Starting buildings: oak, bees, flowers.")
    assert title.startswith("Starting buildings") and body.startswith("# ")


def test_save_and_latest_per_session(tmp_path):
    a = P.save_page("discord_channel_1", "First", BRIEF, base=tmp_path)
    P.save_page("discord_channel_2", "Elsewhere", BRIEF, base=tmp_path)
    b = P.save_page("discord_channel_1", "Second draft", BRIEF, base=tmp_path)
    assert P.latest_page("discord_channel_1", base=tmp_path)["id"] == b["id"] != a["id"]
    assert b["filename"] == "second-draft.md"
    assert P.page_file(b, base=tmp_path).read_text().startswith("# Meadow")
    assert P.latest_page("discord_channel_9", base=tmp_path) is None


def test_page_file_refuses_paths_outside_the_folder(tmp_path):
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("x")
    assert P.page_file({"path": str(outside)}, base=tmp_path / "pages") is None


def test_claims():
    for t in ("The new page is ready — I've got all of that organized there. What first?",
              "I've put it all together in a doc for you.",
              "I've created a document with the plan.",
              "Your design doc is now up."):
        assert P.claims_a_page(t), t
    for t in ("Want me to write this up as a page?",
              "A page of the book fell out.",
              "That adds a nice layer of antagonism to the map."):
        assert not P.claims_a_page(t), t


def test_drop_page_claims_keeps_the_rest_and_offers():
    out = P.drop_page_claims("The new page is ready. What do you want to tackle first?")
    assert "page is ready" not in out and "tackle first" in out and "Ask me to write it up" in out


def test_a_page_saved_through_a_tool_call_is_unwrapped():
    doc = ("# Pond Colony Design\\n\\n## System Design\\nThe pond feeds the frogs; the frogs feed the "
           "mushrooms. " * 3 + "\\\\n\\n## Art Guidelines\\The palette is soft.")
    text = ("I'll create a draft in sandbox.\n<tool_call>{\"tool\": \"sandbox\", \"action\": \"write\", "
            "\"path\": \"/sandbox/pond.md\", \"content\": \"" + doc + "\"}</tool_call>")
    title, body = P.split_title(text)
    assert title == "Pond Colony Design"
    assert "## Art Guidelines\nThe palette is soft." in body
    assert "<tool_call>" not in body and "sandbox" not in body


def test_other_tool_calls_are_dropped():
    title, body = P.split_title("# Notes\n\nShort intro.<tool_call>{\"tool\": \"x\"}</tool_call>")
    assert title == "Notes" and "<tool_call>" not in body
