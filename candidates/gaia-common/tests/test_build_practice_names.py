"""Names her code never defines (PRACTICE_NAMES=1): a fact about her code,
found without running a test, so she is told it even when the tests she sees
pass; the hidden tests don't run on such a try."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

TASK = """=== title
Limits.
=== file
limits.py
=== spec
Write limit(n) -> n, at most 10. limit_text(n) -> the limit as text.
=== visible
from limits import limit
def test_limit():
    assert limit(3) == 3
=== hidden
from limits import limit_text
def test_text_SECRET():
    assert limit_text(30) == "10"
=== solution
def limit(n):
    return min(n, 10)


def limit_text(n):
    return str(limit(n))
"""
# passes the visible test; limit_text uses a name it never imports
UNDEFINED = "def limit(n):\n    return min(n, 10)\n\n\ndef limit_text(n):\n    return to_text(limit(n))\n"


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_NAMES", "1")
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_what_counts_as_defined(bp):
    code = '''import os
from json import loads as read
from gaia.sleep.registry import sleep_task
X = 1


@sleep_task("x")
def run(ctx, *a, **k):
    global LATER
    LATER = [v for v in a if v]
    return os.sep, read("1"), X, len(a), __file__, __name__, Later, missing(ctx)


class Later:
    size = 2
    double = [size * 2]          # the class body reads its own name
    def top(self, n):            # a method named top: Python 3.11's symtable takes it for the module
        rows = [r for r in self.items if r <= n]
        return rows, LATER, ValueError


def uses_self():
    return self.x
'''
    assert bp.undefined_names(code) == [("missing", 11), ("self", 23)]


def test_a_name_is_placed_where_it_is_unbound(bp):
    code = '''class Config:
    def get(self, key):
        return key


class Missing(KeyError):
    def __init__(self, message):
        super().__init__(f"{key}: {message}")
'''
    assert bp.undefined_names(code) == [("key", 8)]


def test_a_decorator_or_default_is_placed_at_its_line(bp):
    code = "import os\n\n\n@sleep_task('x')\ndef run(ctx: Ctx, limit=LIMIT) -> Optional[int]:\n    return os.sep\n\n\nclass A(Base):\n    pass\n"
    assert bp.undefined_names(code) == [("sleep_task", 4), ("Ctx", 5), ("LIMIT", 5), ("Optional", 5), ("Base", 9)]


def test_nothing_said_when_it_cant_be(bp):
    assert bp.undefined_names("from os.path import *\nprint(join)\n") == []
    assert bp.undefined_names("def f(:\n") == []
    assert bp.names_fact("def f():\n    return 1\n") == ""
    assert bp.names_fact("def f():\n    return a + b\n") == \
        "Your code uses names it never defines or imports: a (line 2), b (line 2)."


def test_visible_pass_with_undefined_names_is_told_before_hidden(bp, monkeypatch):
    task = bp.parse_task(TASK, "l", 1)
    ran = []
    real = bp.run_tests
    monkeypatch.setattr(bp, "run_tests", lambda t, c, which: (ran.append(which), real(t, c, which))[1])
    outcome, why = bp.judge(task, UNDEFINED)
    assert outcome == bp.NAMES_UNDEFINED and ran == [("visible",)]
    assert why == "Your code uses names it never defines or imports: to_text (line 6)."
    assert "SECRET" not in why
    assert bp.judge(task, task["solution"]) == ("built", "")


def test_visible_failure_adds_the_names(bp):
    task = bp.parse_task(TASK, "l", 1)
    outcome, why = bp.judge(task, "def limit(n):\n    return cap(n)\n")
    assert outcome == "visible tests fail"
    assert why.endswith("Your code uses names it never defines or imports: cap (line 2).")


def test_retry_prompt_and_rank(bp):
    task = bp.parse_task(TASK, "l", 1)
    why = bp.judge(task, UNDEFINED)[1]
    prompt = bp.retry_prompt("PROMPT", task, [("```python\n" + UNDEFINED + "```", bp.NAMES_UNDEFINED, why)])
    assert "It passes the tests you were given, but:\nYour code uses names" in prompt
    assert bp._RANK["visible tests fail"] < bp._RANK[bp.NAMES_UNDEFINED] < bp._RANK["hidden tests fail"]


def test_off_by_default(bp, monkeypatch):
    monkeypatch.delenv("PRACTICE_NAMES")
    task = bp.parse_task(TASK, "l", 1)
    assert bp.judge(task, UNDEFINED)[0] == "hidden tests fail"
    assert "Your code uses names" not in bp.judge(task, "def limit(n):\n    return cap(n)\n")[1]
