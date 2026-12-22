"""075g: the blind check reads names by code; the model gave way on them."""
from gaia_core.cognition import finding_grounding as fg


def test_swapped_name_contradicts():
    assert fg.name_mark("Harbor Core Index", "Harbor Ships Index", "The Harbor Core Index lists ships.") == "CONTRADICTS"
    assert fg.name_mark("Phase 6", "Tier 6", "It runs in Phase 6.") == "CONTRADICTS"
    assert fg.name_mark("Mira", "Tomas", "The letter went to Mira.") == "CONTRADICTS"
    assert fg.name_mark("NOTES_A.md", "NOTES_B.md", "The newest is NOTES_A.md.") == "CONTRADICTS"


def test_same_name_backed():
    assert fg.name_mark("Harbor Ships Index", "Harbor Ships Index (complete)", "The Harbor Ships Index.") == "HAS"
    assert fg.name_mark("Mira Holt", "Mira Holt and Tomas", "Mira Holt and Tomas.") == "HAS"
    assert fg.name_mark("tide_speaker", "Tide Speaker", "tide_speaker, on the CPU.") == "HAS"


def test_not_names_left_to_the_model():
    assert fg.name_mark("Tidepools", "Rock pools", "Tidepools.") is None       # a capital that starts a sentence
    assert fg.name_mark("ALL classes above threshold", "Four", "this returns ALL classes above threshold") is None
    assert fg.name_mark("Consolidated tool definitions", "A registry of tools", "x") is None


def test_blind_check_catches_a_swapped_name_the_model_passes():
    answers = iter([
        "Q: What is the index that lists the ships called?\nA: Harbor Core Index",
        "1: Harbor Ships Index (complete)",
        "1.1 | HAS",   # the model gives way; code reads the name
    ])
    claim = "The Harbor Core Index lists the ships."
    fg._QUESTIONS_MEMO.clear()
    assert fg.confirm_blind(claim, claim, "The Harbor Ships Index lists 40 ships.", "", lambda m: next(answers, "")) == fg.CONFIRMED
