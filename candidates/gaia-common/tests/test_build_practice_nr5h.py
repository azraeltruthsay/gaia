"""The build practice scorer (nr5h), with made-up answers in place of hers."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")


@pytest.fixture(scope="module")
def bp():
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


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
def test_none_SECRET():
    assert add(None, 2) == 2
=== solution
def add(a, b):
    return (a or 0) + (b or 0)
"""
CHANGE = """=== title
Add three.
=== file
add.py
=== spec
add() takes an optional third number.
=== start
def add(a, b):
    return a + b
=== keep
from add import add
def test_two():
    assert add(1, 2) == 3
=== visible
from add import add
def test_three():
    assert add(1, 2, 3) == 6
=== hidden
from add import add
def test_zero():
    assert add(1, 2, 0) == 3
=== solution
def add(a, b, c=0):
    return a + b + c
"""
GOOD = "def add(a, b):\n    return (a or 0) + (b or 0)"


def block(code):
    return f"```python\n{code}\n```"


def patch(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


def play(bp, text, *answers):
    asked = []

    def ask(prompt, temperature):
        asked.append(prompt)
        return answers[len(asked) - 1]
    return bp.run_task(bp.parse_task(text, "t", 1), ask, len(answers), [0.6]), asked


def test_built_on_the_second_try(bp):
    row, asked = play(bp, WRITE, block("def add(a, b):\n    return a - b"), block(GOOD))
    assert row["rounds"] == ["visible tests fail", "built"]
    assert "assert add(1, 2) == 3" in asked[1] and "return a - b" in asked[1]


def test_hidden_failure_ends_it_and_is_never_shown(bp):
    row, asked = play(bp, WRITE, block("def add(a, b):\n    return a + b"), "never asked")
    assert row["rounds"] == ["hidden tests fail"] and len(asked) == 1
    assert "SECRET" not in asked[0] and "(a or 0)" not in asked[0]


def test_no_code_and_bad_python(bp):
    row, asked = play(bp, WRITE, "", block("def add(a, b:\n    pass"), block(GOOD))
    assert row["rounds"] == ["no usable code", "no usable code", "built"]
    assert "isn't valid Python" in asked[2]


def test_a_repeat_is_named(bp):
    wrong = block("def add(a, b):\n    return 0")
    row, asked = play(bp, WRITE, wrong, wrong, wrong)
    assert "same as your try 1" not in asked[1] and "same as your try 1" in asked[2]
    assert row["repeats"] == [2, 3]


def test_a_feature_is_a_patch_and_may_not_break_the_rest(bp):
    old = "def add(a, b):\n    return a + b"
    row, asked = play(bp, CHANGE, patch(old, "def add(a, b, c):\n    return a + b + c"),
                      patch(old, "def add(a, b, c=0):\n    return a + b + c"))
    assert row["rounds"] == ["breaks what worked", "built"]
    assert "<<<<<<< SEARCH" in asked[0] and "@@" not in asked[0]


def test_her_code_gets_no_network(bp):
    code = "import socket\ndef add(a, b):\n    socket.create_connection(('127.0.0.1', 1))"
    assert "no network in build practice" in bp.attempt(bp.parse_task(WRITE), block(code))[1]


def test_an_endless_loop_is_stopped(bp, monkeypatch):
    monkeypatch.setattr(bp, "TEST_TIMEOUT", 4)
    assert bp.attempt(bp.parse_task(WRITE), block("while True:\n    pass"))[0] == "visible tests fail"


def test_a_task_must_be_whole(bp):
    with pytest.raises(ValueError, match="hidden"):
        bp.parse_task(WRITE.replace("=== hidden", "=== visible"))
    with pytest.raises(ValueError, match="start and keep"):
        bp.parse_task(CHANGE.replace("=== keep", "=== hidden"))
