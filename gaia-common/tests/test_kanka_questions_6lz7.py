"""Questions from Kanka snapshots, by code (6lz7). A made-up world."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "kanka_questions.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "kanka_questions.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

OLD = """# Kanka Snapshot 2026-01-01

## Characters

### Mira Fenwick

Title: Lady · Type: Baker · Kanka ID: 1 · Private

Location: Oakden · Family: Tull

A baker.
"""
NEW = """# Kanka Snapshot 2026-02-01

## Locations

### Oakden

Type: Village · Kanka ID: 2

Parent: Greenvale

### Greenvale

Type: Region · Kanka ID: 3

## Families

### Fenwick

Type: Family · Kanka ID: 5 · Private

## Characters

### Mira Fenwick

Title: Lady · Type: Baker · Kanka ID: 1 · Private

Location: Oakden · Family: Fenwick

A baker. DM SECRET: not really a baker.

### Tobin Crane

Type: Guard · Kanka ID: 4

Location: Oakden
"""


@pytest.fixture
def kq(tmp_path):
    spec = importlib.util.spec_from_file_location("kanka_questions", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kanka_questions"] = mod
    spec.loader.exec_module(mod)
    (tmp_path / "Kanka Snapshot 2026-01-01.md").write_text(OLD)
    (tmp_path / "Kanka Snapshot 2026-02-01.md").write_text(NEW)
    return mod, tmp_path


def test_entries_and_their_lines(kq):
    mod, d = kq
    e = mod.parse(NEW)
    assert e["Mira Fenwick"] == {"kind": "Characters", "private": True, "Title": "Lady", "Type": "Baker", "id": "1",
                                 "Location": "Oakden", "Family": "Fenwick"}
    assert e["Oakden"]["Parent"] == "Greenvale" and e["Oakden"]["private"] is False


def test_every_kind_with_its_answer(kq):
    mod, d = kq
    qs, date, n = mod.build(d, absent=1)
    assert date == "2026-02-01" and n == 5
    by = {}
    for q in qs:
        by.setdefault(q["kind"], []).append(q)
    facts = {q["question"]: q["answer"] for q in by["fact"]}
    assert facts["Where can Tobin Crane be found?"] == "Oakden"
    assert facts["Where is Oakden?"] == "Greenvale"
    assert "Which family is Mira Fenwick part of?" not in facts        # the name gives it away
    assert [(q["answer"], q["via"]) for q in by["two_step"]] == [("Greenvale", "Oakden"), ("Greenvale", "Oakden")]
    assert by["changed"][0]["was"] == "Tull" and by["changed"][0]["answer"] == "Fenwick"
    assert by["absent"][0]["answer"] is None
    assert by["absent"][0]["about"][0] not in ("Mira Fenwick", "Tobin Crane")
    assert all(q["private"] for q in qs if "Mira Fenwick" in q["about"])


def test_near_giveaways_player_lines_and_two_kinds_of_absent(kq):
    mod, d = kq
    assert mod.given_away("Stoella Thelanay", "Thelan") and mod.given_away("Davidius Thelenay", "Thelan")
    assert mod.given_away("Cato Stoke", "Stokk") and not mod.given_away("Tobin Crane", "Oakden")
    assert mod.about_a_player("Player character (Someone)") and not mod.about_a_player("Court wizard")
    qs, _, _ = mod.build(d, absent=4)
    absent = [q for q in qs if q["kind"] == "absent"]
    assert {q["near_miss"] for q in absent} == {True, False}


def test_accepted_names(kq):
    mod, d = kq
    e = mod.parse(NEW.replace("Family: Fenwick", "Family: Fenwicks"))
    assert set(mod.accepted("Fenwicks", e, {})) >= {"Fenwicks", "Fenwick"}       # plural or singular
    e["Rook Thelanay"] = {"kind": "Characters", "Family": "Thelan"}
    assert "Thelanay" in mod.accepted("Thelan", e, {})                          # the name its people use
    e["Ash the Grey"] = {"kind": "Characters", "Family": "Thelan"}
    assert "Grey" not in mod.accepted("Thelan", e, {})                          # not every last word
    assert mod.accepted("Court wizard, aspiring", e, {}) == ["Court wizard, aspiring"]
    assert "Oakvale" in mod.accepted("Oakden", e, {"Oakden": ["Oakvale"]})      # the DM's own aliases
    assert mod.accepted(None, e, {}) == []


def test_an_alternate_reality_is_not_asked_about(kq):
    mod, d = kq
    other = NEW + """
### Old Game

Type: Campaign archive: alternate reality · Kanka ID: 9

### Gale Hollow

Type: Town · Kanka ID: 10

Another world, not Heimr.
"""
    e = mod.parse(other)
    assert "Old Game" not in e and "Gale Hollow" not in e and "Oakden" in e
