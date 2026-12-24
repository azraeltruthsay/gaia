"""ltsu: lessons are only her own passing practice answers, from a draw's
practice part, re-checked here, with a thought she closed herself."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

WRITE = """=== title
Add.
=== file
add.py
=== spec
Write add(a, b). None counts as 0.
=== visible
from add import add
def test_add():
    assert add(1, 2) == 3
=== hidden
from add import add
def test_none():
    assert add(None, 2) == 2
=== solution
def add(a, b):
    return (a or 0) + (b or 0)
"""
GOOD = "```python\ndef add(a, b):\n    return (a or 0) + (b or 0)\n```"
HALF = "```python\ndef add(a, b):\n    return a + b\n```"


@pytest.fixture
def bp():
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def _try(answer, thought, outcome="built"):
    return {"round": 1, "prompt": "Write add.py.", "answer": answer, "thought": thought, "outcome": outcome}


def test_only_her_own_closed_passing_practice_answers(bp, tmp_path):
    (tmp_path / "tasks" / "level1").mkdir(parents=True)
    for tid in ("a", "b", "c", "d", "e", "x"):
        (tmp_path / "tasks" / "level1" / f"{tid}.task").write_text(WRITE)
    (tmp_path / "draws.jsonl").write_text(json.dumps(
        {"weights": "code_v1", "start": "untrained", "seed": 1, "exam": ["x"], "practice": list("abcde")}) + "\n")
    rows = [
        {"id": "a", "level": 1, "outcome": "built", "tries": [_try(HALF, "first", "hidden tests fail"),
                                                              _try(GOOD, "None must count as 0, so or 0.")]},
        {"id": "b", "level": 1, "outcome": "built", "tries": [_try(GOOD, "so the\n\n" + bp.CLOSE_FILE)]},
        {"id": "c", "level": 1, "outcome": "hidden tests fail", "tries": [_try(HALF, "plain sum", "hidden tests fail")]},
        {"id": "d", "level": 1, "outcome": "built", "tries": [_try(HALF, "wrongly marked built")]},
        {"id": "e", "level": 1, "outcome": "built", "tries": [_try(GOOD, "")]},
        {"id": "x", "level": 1, "outcome": "built", "tries": [_try(GOOD, "an exam answer")]},
    ]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got, left = bp.lessons(tmp_path, "code_v1", [tmp_path / "r.jsonl"])
    assert [r["task"] for r in got] == ["a"]
    assert got[0]["thought"] == "None must count as 0, so or 0." and got[0]["answer"] == GOOD
    assert got[0]["messages"] == [{"role": "user", "content": "Write add.py."}] and got[0]["closed"]
    assert left == {"not in the practice part": 1, "not built": 1, "fails a test here": 1,
                    "thought cut at its budget": 1, "no thought": 1}
