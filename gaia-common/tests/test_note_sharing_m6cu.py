"""m6cu: what a person says may be shared about them, and what may not."""

import pytest

from gaia_common.utils.people import PeopleRegistry, mentioned_line, note_sharing


@pytest.fixture
def reg(tmp_path):
    r = PeopleRegistry(root=tmp_path)
    r.create("Robin", accounts=[{"kind": "discord", "id": "22222222222222222"}])
    return r


def robin(reg):
    return reg.find_by_name("Robin")[0]


def shared(reg):
    return [f["text"] for f in robin(reg)["facts"] if f.get("share")]


def test_a_statement_given_to_share_is_kept_and_marked(reg):
    assert note_sharing(robin(reg), "You can tell people I'm a nurse in Spokane.", reg) == "shared"
    assert shared(reg) == ["Robin is a nurse in Spokane"]


def test_that_points_at_what_they_just_said(reg):
    assert note_sharing(robin(reg), "My dog is named Pip. Feel free to share that with anyone.", reg) == "shared"
    assert shared(reg) == ["Robin's dog is named Pip"]


def test_that_can_point_at_their_last_message(reg):
    assert note_sharing(robin(reg), "you can mention it to others", reg, previous="I play the cello.") == "shared"
    assert shared(reg) == ["Robin: I play the cello"]


def test_an_existing_fact_is_marked_not_repeated(reg):
    reg.add_fact(robin(reg)["id"], "Robin is a nurse in Spokane", told_by="Azrael")
    note_sharing(robin(reg), "It's fine to share that I'm a nurse in Spokane", reg)
    assert len(robin(reg)["facts"]) == 1 and shared(reg) == ["Robin is a nurse in Spokane"]


@pytest.mark.parametrize("text", ["You can tell me about the weather?", "Can you tell me who Andy is?",
                                  "You can share your screen", "Tell people hi"])
def test_asking_her_to_tell_something_is_not_sharing(reg, text):
    assert note_sharing(robin(reg), text, reg) == ""
    assert robin(reg).get("facts", []) == []


def test_keep_that_between_us_takes_back_the_last_one(reg):
    note_sharing(robin(reg), "You can tell people I'm a nurse in Spokane.", reg)
    note_sharing(robin(reg), "You can tell people my dog is named Pip.", reg)
    assert note_sharing(robin(reg), "Actually, keep that between us.", reg) == "unshared"
    assert shared(reg) == ["Robin is a nurse in Spokane"]


def test_a_stranger_then_hears_what_was_shared(reg):
    note_sharing(robin(reg), "You can tell people I'm a nurse in Spokane.", reg)
    line = mentioned_line("Who's Robin?", "x", reg, teller={"id": "discord:99999999999999999"})
    assert "nurse in Spokane" in line
