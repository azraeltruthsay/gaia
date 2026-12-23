"""hglq.3: she quotes the right line and calls a changed claim supported; code compares."""
from gaia_core.cognition import finding_grounding as fg

SRC = ("Harbor log: 40 ships listed. Muted: yes. Last sync 06:00.\n"
       "The Lantern Guild keeps the north pier.\n"
       "Milestones: launches, repairs, voyages")


def _gen(answer):
    return lambda messages: answer


def test_a_changed_name_beside_the_line_she_quoted_is_a_contradiction():
    claim = "The Copper Guild keeps the north pier."
    assert fg.confirm_direct(claim, claim, SRC, "",
                             _gen("The Lantern Guild keeps the north pier.\nSUPPORTED")) == fg.CONFIRMED


def test_a_changed_number_is_a_contradiction():
    claim = "Harbor log lists 400 ships."
    assert fg.confirm_direct(claim, claim, SRC, "", _gen("Harbor log: 40 ships listed.\nSUPPORTED")) == fg.CONFIRMED


def test_a_true_rewording_stays_backed():
    claim = "The north pier is kept by the Lantern Guild."
    assert fg.confirm_direct(claim, claim, SRC, "",
                             _gen("The Lantern Guild keeps the north pier.\nSUPPORTED")) == fg.REJECTED


def test_an_item_number_is_not_a_change_when_her_line_has_no_numbers():
    claim = "Milestones cover launches, repairs and voyages 4."
    assert fg.changed_from_quote(claim, "Milestones: launches, repairs, voyages") == []


def test_the_check_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("GROUNDING_QUOTE_CHECK", "0")
    claim = "The Copper Guild keeps the north pier."
    assert fg.confirm_direct(claim, claim, SRC, "",
                             _gen("The Lantern Guild keeps the north pier.\nSUPPORTED")) == fg.REJECTED
