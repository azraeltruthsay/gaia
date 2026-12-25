"""l474, 2026-12-25 project-channel probe: an announced lookup and her store's
name still reached the reply ("Checking my memory. No — I don't have any
record of us discussing procedural lighthouses in Palace.")."""
import pytest

from gaia_core.cognition.voice_gate import strip_lookup_narration


@pytest.mark.parametrize("said, kept", [
    ("Checking my memory.\nNo — I don't have any record of us discussing procedural lighthouses in Palace.",
     "No — I don't have any record of us discussing procedural lighthouses."),
    ("Let me check my memory. Yes, we picked a top-down camera.", "Yes, we picked a top-down camera."),
    ("I looked, and nothing turned up from my palace.", "I looked, and nothing turned up."),
])
def test_lookup_narration_is_cut(said, kept):
    out, n = strip_lookup_narration(said)
    assert n and out == kept


@pytest.mark.parametrize("said", [
    "The king waited in the palace.",
    "Let me check the lighthouse plans you sent and come back with ideas for the fog.",
    "Your notes look good to me.",
    "Search the old docks first, then the tower.",
])
def test_ordinary_sentences_stay(said):
    assert strip_lookup_narration(said) == (said, 0)


@pytest.mark.parametrize("said, web", [
    ("What about a game where you play as the ghost of a lighthouse keeper?", False),
    ("It sounds like we are aiming at Generation Ship", False),
    ("Can you look up how Godot handles fog shaders?", True),
])
def test_a_project_channel_searches_the_web_only_when_asked(monkeypatch, said, web):
    from gaia_core.cognition.turn import retrieval, tool_routing
    monkeypatch.setattr(tool_routing, "in_project_channel", lambda sid: sid == "discord_channel_1")
    vetoed = retrieval.web_vetoes(said, [], "discord_channel_1", None, None, None, False)
    assert vetoed is (not web)
