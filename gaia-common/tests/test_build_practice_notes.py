"""dw0q step 1: with PRACTICE_NOTES=1 she may write NOTES after her edit; they
are never read as code, and her next try sees them."""
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

TASK = {"id": "add", "level": 1, "file": "add.py", "title": "Add three", "spec": "add() takes a third number.",
        "start": "def add(a, b):\n    return a + b\n",
        "keep": "from add import add\ndef test_two():\n    assert add(1, 2) == 3\n",
        "visible": "from add import add\ndef test_three():\n    assert add(1, 2, 3) == 6\n",
        "hidden": "from add import add\ndef test_zero():\n    assert add(0, 0, 0) == 0\n"}
EDIT = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b{}\n```"
WRONG = EDIT.format("") + "\nNOTES:\nc has a default of 0; the sum still leaves c out"
RIGHT = EDIT.format(" + c")


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_TOOLS", "1")
    monkeypatch.setenv("PRACTICE_NOTES", "1")
    monkeypatch.delenv("PRACTICE_SELF_TESTS", raising=False)
    monkeypatch.delenv("PRACTICE_CARRY_THOUGHT", raising=False)
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_notes_after_the_last_code_block_are_hers_and_not_code(bp):
    answer, notes = bp.her_notes(WRONG)
    assert notes == "c has a default of 0; the sum still leaves c out"
    assert answer == EDIT.format("")
    assert bp.attempt_code(TASK, WRONG) == bp.attempt_code(TASK, EDIT.format(""))
    inside = "SCOPE: change add\nTOOL: functions\n```python\n# NOTES: not hers\ndef add(a, b, c=0):\n    return a + b + c\n```"
    assert bp.her_notes(inside) == (inside, "")       # in the code: not notes
    patch = ("SCOPE: change add\nTOOL: patch\n<<<<<<< SEARCH\nNOTES: in the old code\n=======\nx\n"
             ">>>>>>> REPLACE\nNOTES:\nmine")
    assert bp.her_notes(patch)[1] == "mine"


def test_the_prompt_offers_notes_only_when_on(bp, monkeypatch):
    assert "NOTES:" in bp.build_prompt(TASK) and "then your NOTES" in bp.build_prompt(TASK)
    monkeypatch.setenv("PRACTICE_NOTES", "0")
    assert "NOTES" not in bp.build_prompt(TASK)


def test_her_next_try_sees_her_notes_once(bp):
    prompts, answers = [], iter([WRONG, RIGHT])

    def ask(prompt, temperature):
        prompts.append(prompt)
        return next(answers)
    row = bp.run_task(TASK, ask, rounds=3, temps=[0.3])
    assert row["outcome"] == "built" and row["tries"][0]["her_notes"].startswith("c has a default")
    retry = prompts[1]
    assert "--- Your notes from your last try ---\nc has a default of 0" in retry
    assert retry.count("the sum still leaves c out") == 1       # not again inside her shown answer
    assert retry.index("Your notes from") < retry.index("--- Your last try ---")
