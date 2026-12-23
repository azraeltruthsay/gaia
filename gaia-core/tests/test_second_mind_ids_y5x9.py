"""y5x9: an issue id ("gi-c27955") was split and its digits doubted as a figure."""
from gaia_core.cognition import finding_grounding as fg
from gaia_core.cognition.second_mind import unbacked

KNOWN = "issue(list): gi-c27955 open 'Lantern pier lights'; gi-84154e open; sv-1a2b3c4d closed"


def test_an_issue_id_she_read_is_backed_whole():
    assert unbacked("Two are open: gi-c27955 and gi-84154e.", KNOWN) == []
    assert unbacked("The closed one is sv-1a2b3c4d.", KNOWN) == []


def test_an_id_she_did_not_read_is_doubted_whole_not_its_digits():
    out = unbacked("Also open: gi-d31337.", KNOWN)
    assert out == ["gi-d31337"]
    assert "31337" not in out


def test_bead_ids_hashes_and_versions_count_whole():
    known = "Bead Harbor-ab12 fixed in commit 1a2b3c4 (release v2.1)."
    assert unbacked("Harbor-ab12 landed in 1a2b3c4, shipped as v2.1.", known) == []
    assert unbacked("Harbor-cd34 landed in 9f8e7d6, shipped as v3.4.", known) == ["Harbor-cd34", "9f8e7d6", "v3.4"]


def test_real_changed_numbers_are_still_caught():
    assert unbacked("She is in Gear 16.", "She is in Gear 2.") == ["16"]
    assert unbacked("Harbor log lists 400 ships.", "Harbor log: 40 ships listed.") == ["400"]
    assert unbacked("Since 2026-11-12 it holds 7 ships.", "Since 2026-11-12 it holds 7 ships.") == []


def test_the_quote_check_matches_ids_whole():
    quote = "Open issues: gi-c27955 (pier lights)."
    assert fg.changed_from_quote("gi-c27955 is open, about the pier lights.", quote) == []
    assert fg.changed_from_quote("gi-c27966 is open, about the pier lights.", quote) == ["gi-c27966"]
