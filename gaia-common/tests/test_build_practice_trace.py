"""What her code did: a failing test she can see is traced through her file
(PRACTICE_TRACE=1); hidden tests never are."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

TASK = """=== title
Days.
=== file
days.py
=== spec
Write short(name) -> the day's three letters, capitalised. Unknown raises ValueError.
=== visible
from days import short
def test_short():
    assert short("wednesday") == "Wed"
=== hidden
from days import short
def test_unknown_SECRET():
    import pytest
    with pytest.raises(ValueError):
        short("x")
=== solution
def short(name):
    k = name[:3].lower()
    names = {"mon": "Mon", "tue": "Tue", "wed": "Wed", "thu": "Thu",
             "fri": "Fri", "sat": "Sat", "sun": "Sun"}
    if k not in names:
        raise ValueError(name)
    return names[k]
"""
SLIP = '''def short(name):
    names = {
        "mon": "Mon",
        "wed": "Wed",
    }
    k = name[:3].lower()
    if k in names.values():
        return names[k]
    return None
'''
NO_ERROR = "def short(name):\n    return name[:3].capitalize()\n"


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_TRACE", "1")
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a_visible_failure_shows_what_her_code_did(bp):
    task = bp.parse_task(TASK, "d", 1)
    outcome, why = bp.judge(task, SLIP)
    assert outcome == "visible tests fail"
    shown = why[why.index("What your code did in test_short"):]
    assert "k = 'wed'" in shown and "<- short returns None" in shown
    assert "if k in names.values():" in shown
    assert '"mon": "Mon",' not in shown                 # lines inside a literal are left out
    assert "SECRET" not in why


def test_a_hidden_failure_is_never_traced(bp):
    task = bp.parse_task(TASK, "d", 1)
    outcome, why = bp.judge(task, NO_ERROR)
    assert outcome == "hidden tests fail" and "What your code did" not in why


def test_off_by_default(bp, monkeypatch):
    monkeypatch.delenv("PRACTICE_TRACE")
    outcome, why = bp.judge(bp.parse_task(TASK, "d", 1), SLIP)
    assert outcome == "visible tests fail" and "What your code did" not in why


def test_a_long_run_keeps_its_start_and_end(bp):
    loop = "def short(name):\n    n = 0\n    for i in range(500):\n        n += i\n    return None\n"
    _, why = bp.judge(bp.parse_task(TASK, "d", 1), loop)
    assert "steps left out" in why and "<- short returns None" in why
    assert len(why) < 9000
