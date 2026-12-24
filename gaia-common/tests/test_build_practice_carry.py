"""qpjo: with PRACTICE_CARRY_THOUGHT=1 a retry shows the end of her own last
thought; off, nothing of it."""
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
WRONG = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b\n```"
RIGHT = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b + c\n```"


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_TOOLS", "1")
    monkeypatch.delenv("PRACTICE_SELF_TESTS", raising=False)
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a_long_thought_keeps_its_end_from_a_line_start(bp, monkeypatch):
    monkeypatch.setenv("PRACTICE_THOUGHT_CHARS", "50")
    thought = "restating the task\n" * 20 + "so c must be added too"
    kept = bp.carried(thought)
    assert kept.startswith("(the first part is left out)\n")
    assert kept.endswith("so c must be added too") and len(kept) < 90
    assert bp.carried("short") == "short"


def _two_tries(bp, monkeypatch, carry):
    practice = importlib.import_module("self_repair_practice")
    monkeypatch.setenv("PRACTICE_CARRY_THOUGHT", "1" if carry else "0")
    prompts, answers = [], iter([WRONG, RIGHT])

    def ask(prompt, temperature):
        prompts.append(prompt)
        practice.LAST_CALL.clear()
        practice.LAST_CALL["thought"] = f"thinking about try {len(prompts)}: c is forgotten in the sum"
        return next(answers)
    row = bp.run_task(TASK, ask, rounds=3, temps=[0.3])
    return row, prompts


def test_on_the_retry_shows_her_last_thought(bp, monkeypatch):
    row, prompts = _two_tries(bp, monkeypatch, carry=True)
    assert row["outcome"] == "built" and len(prompts) == 2
    assert "--- Your thinking on your last try (its end) ---" in prompts[1]
    assert "thinking about try 1: c is forgotten" in prompts[1]
    assert prompts[1].index("Your thinking") < prompts[1].index("--- Your last try ---")


def test_off_the_retry_shows_none_of_it(bp, monkeypatch):
    row, prompts = _two_tries(bp, monkeypatch, carry=False)
    assert len(prompts) == 2 and "thinking about try 1" not in prompts[1]
