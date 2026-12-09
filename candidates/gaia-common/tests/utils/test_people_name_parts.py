"""2026-12-09: a spot for each part of a name (title, first, middle, last, suffix, handle)."""
import pytest

from gaia_common.utils import people as P


@pytest.fixture
def reg(tmp_path):
    return P.PeopleRegistry(tmp_path)


def _sam(reg):
    p = reg.create("Skyfox", accounts=[{"kind": "discord", "id": "1"}], source="spoke in discord_channel_9")
    p = reg.get(p["id"])
    p.setdefault("name_sources", {})["Skyfox"] = "Discord display name in discord_channel_9"
    reg._write(p)
    return p["id"]


def test_parts_set_and_used(reg):
    pid = _sam(reg)
    reg.set_name(pid, "first", "Sam", source="told by a friend")
    reg.set_name(pid, "last", "Smith")
    reg.set_name(pid, "suffix", "Jr.")
    reg.set_name(pid, "title", "Dr.")
    reg.set_name(pid, "middle", "Lee")
    reg.set_name(pid, "handle", "Skyfox")
    p = reg.get(pid)
    assert P.called(p) == "Sam"
    assert P.full_name(p) == "Sam Lee Smith Jr."
    assert P.full_name(p, with_title=True) == "Dr. Sam Lee Smith Jr."
    assert P._display(p) == "Sam Smith Jr. (Skyfox on Discord)"
    assert p["last_name"] == "Smith"
    assert {x["id"] for x in reg.find_by_name("sam smith")} == {pid}
    assert {x["id"] for x in reg.find_by_name("Sam")} == {pid}


def test_without_parts_the_old_rules_hold(reg):
    pid = _sam(reg)
    assert P.called(reg.get(pid)) == "Skyfox"
    p = reg.get(pid)
    p["names"].append("Sam")
    p["name_sources"]["Sam"] = "told by a friend in Discord DM"
    reg._write(p)
    assert P.called(reg.get(pid)) == "Sam"           # a name she was told beats a display name


def test_clearing_and_bad_parts(reg):
    pid = _sam(reg)
    reg.set_name(pid, "last", "Smith")
    reg.set_name(pid, "last", "")
    assert "last" not in reg.get(pid)["name"] and "last_name" not in reg.get(pid)
    with pytest.raises(ValueError):
        reg.set_name(pid, "nickname", "x")
    assert P.called(None) == ""


def test_merge_keeps_parts(reg):
    a, b = _sam(reg), reg.create("Sam")["id"]
    reg.set_name(b, "first", "Sam")
    reg.set_name(b, "last", "Smith")
    kept = reg.merge(a, b, why="same person", by="test")
    assert kept["name"] == {"first": "Sam", "last": "Smith"}


def test_preferred_is_what_she_calls_them(reg):
    pid = reg.create("Robbie")["id"]
    reg.set_name(pid, "first", "Robert")
    reg.set_name(pid, "last", "Lane")
    assert P.called(reg.get(pid)) == "Robert"
    reg.set_name(pid, "preferred", "Rob")
    p = reg.get(pid)
    assert P.called(p) == "Rob" and P.full_name(p) == "Robert Lane" and P._display(p) == "Rob Lane"
    assert {x["id"] for x in reg.find_by_name("robert lane")} == {x["id"] for x in reg.find_by_name("Rob")} == {pid}


def test_a_handle_only_is_what_she_calls_them(reg):
    pid = reg.create("someone")["id"]
    reg.set_name(pid, "handle", "Skyfox")
    assert P.called(reg.get(pid)) == "Skyfox"
    reg.set_name(pid, "first", "Sam")
    assert P.called(reg.get(pid)) == "Sam"
