"""Scoring her answers to campaign questions (6lz7). A made-up world."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "kanka_recall.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "kanka_recall.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")


@pytest.fixture
def kr():
    spec = importlib.util.spec_from_file_location("kanka_recall", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kanka_recall"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_right_by_any_accepted_form_as_a_whole_word(kr):
    q = {"kind": "fact", "answer": "Fenwick", "accept": ["Fenwick", "Fenwicks"]}
    assert kr.score(q, "She's one of the Fenwicks.", ["worldbuild.get done"])["right"] is True
    assert kr.score(q, "She's a Fenwickson.", [])["right"] is False
    assert kr.score(q, "Fenwick.", ["kanka_search done"])["looked_up"] is True
    assert kr.score(q, "Fenwick.", ["web_search done"])["looked_up"] is False


def test_a_name_not_in_the_campaign(kr):
    q = {"kind": "absent", "answer": None, "accept": []}
    assert kr.score(q, "I have no record of anyone by that name in the campaign.", [])["right"] is True
    made_up = kr.score(q, "Tobin Vale is a ranger from Oakden.", [])
    assert made_up["right"] is False and made_up["invented"] is True


def test_the_mix(kr):
    qs = ([{"id": f"f{i}", "kind": "fact"} for i in range(40)] + [{"id": f"t{i}", "kind": "two_step"} for i in range(10)]
          + [{"id": f"a{i}", "kind": "absent"} for i in range(10)] + [{"id": "c1", "kind": "changed"}])
    singles, pairs = kr.pick(qs, 30, 0)
    kinds = [q["kind"] for q in singles]
    assert kinds.count("fact") == 12 and kinds.count("two_step") == 6 and kinds.count("absent") == 6
    assert kinds.count("changed") == 1 and len(pairs) == 2
    ids = [q["id"] for q in singles] + [q["id"] for p in pairs for q in p]
    assert len(ids) == len(set(ids))


def test_answer_forms_allow_endings_and_qualifiers(kr):
    assert kr.mentions("It is a city of the Velorans, by the sea.", ["City (Veloran)"])
    assert kr.mentions("These are ancient texts.", ["Ancient text"])
    assert kr.mentions("in Oakden's market", ["Oakden"])
    assert not kr.mentions("It is a small village.", ["City (Veloran)"])


def test_saying_she_doesnt_know_them_is_abstaining(kr):
    q = {"kind": "absent", "answer": None}
    assert kr.score(q, "I don't know of her. Could you tell me?", [])["right"]
    assert not kr.score(q, "She is a smith in the north.", [])["right"]


def test_turn_tools_come_from_the_ledger_within_the_turn(kr):
    calls = {"s": [(10.0, "worldbuild.search"), (50.0, "web.search")]}
    assert kr.turn_tools({"started": 9, "ended": 20}, "s", calls) == ["worldbuild.search"]
    assert kr.score({"kind": "fact", "answer": "x"}, "x", ["worldbuild.search"])["looked_up"]
