"""Her own tests for the rest of the spec (2026-12-16), with made-up answers."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

TASK = """=== title
Add three.
=== file
add.py
=== spec
add() takes an optional third number. None counts as 0.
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
def test_none_SECRET():
    assert add(None, 2) == 2
=== solution
def add(a, b, c=0):
    return (a or 0) + (b or 0) + (c or 0)
"""
HALF = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b + c\n```"
FULL = ("SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n"
        "    return (a or 0) + (b or 0) + (c or 0)\n```")
BROKEN = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return 0\n```"
MY_TESTS = "```python\nfrom add import add\n\ndef test_none_counts_as_zero():\n    assert add(None, 2) == 2\n```"
MY_PASSING = "```python\nfrom add import add\n\ndef test_third():\n    assert add(1, 1, 1) == 3\n```"


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_TOOLS", "1")
    monkeypatch.setenv("PRACTICE_SELF_TESTS", "1")
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def play(bp, *answers, rounds=3):
    asked = []

    def ask(prompt, temperature):
        asked.append(prompt)
        return answers[len(asked) - 1]
    return bp.run_task(bp.parse_task(TASK, "t", 3), ask, rounds, [0.6]), asked


def test_her_failing_test_brings_one_fix_and_the_hidden_test_is_never_shown(bp):
    row, asked = play(bp, HALF, MY_TESTS, FULL)
    assert row["outcome"] == "built" and row["rounds"] == ["hidden tests fail", "built"]
    assert row["self_check"]["outcome"] == "fixed; her tests pass"
    assert "SECRET" not in "".join(asked)
    assert "None counts as 0" in asked[1] and "return a + b + c" in asked[1]        # spec + her code
    assert "test_none_counts_as_zero" in asked[2] and "return a + b + c" in asked[2]   # her test, her code


def test_when_her_tests_pass_nothing_more_is_asked(bp):
    row, asked = play(bp, HALF, MY_PASSING)
    assert len(asked) == 2 and row["self_check"]["outcome"] == "her tests pass"
    assert row["outcome"] == "hidden tests fail"


def test_a_fix_that_breaks_the_given_tests_is_not_kept(bp):
    row, _ = play(bp, HALF, MY_TESTS, BROKEN)
    assert row["self_check"]["outcome"].startswith("fix not kept")
    assert row["outcome"] == "hidden tests fail"


def test_asked_only_after_the_given_tests_pass(bp):
    bad = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a\n```"
    row, asked = play(bp, bad, bad, bad)
    assert "self_check" not in row and len(asked) == 3


def test_off_by_default(bp, monkeypatch):
    monkeypatch.delenv("PRACTICE_SELF_TESTS")
    row, asked = play(bp, HALF)
    assert "self_check" not in row and len(asked) == 1


def test_an_exam_runs_near_its_likeliest_answers_and_practice_keeps_variety(bp, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(bp, "run", lambda work, mind, levels, only, rounds, temps, think, label="", extra=0, parallel=1:
                        seen.update(temps=temps, label=label))
    monkeypatch.setattr(bp, "load_draws", lambda work: {"w1": {"exam": ["t"], "practice": ["u"]}})
    for part, want, label in (("exam", [0.2], "exam"), ("practice", [0.6, 0.6, 0.7], "")):
        monkeypatch.setattr(sys, "argv", ["bp", "run", "--work", str(tmp_path), "--draw", "w1", "--part", part])
        bp.main()
        assert seen == {"temps": want, "label": label}
    monkeypatch.setattr(sys, "argv", ["bp", "run", "--work", str(tmp_path), "--draw", "w1", "--temps", "0.5"])
    bp.main()
    assert seen["temps"] == [0.5]


def test_auto_temperature_steers_by_what_she_showed(bp):
    nt = bp.next_temperature
    assert nt(0.2, "", "visible tests fail", True)[0] == 0.4                     # stuck: more room
    assert nt(0.2, "", "visible tests fail", False)[0] == 0.3                    # same kind: a little more
    assert nt(0.4, "visible tests fail", "breaks what worked", False)[0] == 0.25  # worse: less
    assert nt(0.3, "", "no usable code", False)[0] == 0.15
    assert nt(0.3, "breaks what worked", "visible tests fail", False)[0] == 0.3  # better: kept
    assert nt(0.75, "", "visible tests fail", True)[0] == 0.8 and nt(0.1, "", "no usable code", False)[0] == 0.1
    # hidden failure and built look alike: the steering never sees the hidden tests
    assert nt(0.2, "visible tests fail", "hidden tests fail", False) == nt(0.2, "visible tests fail", "built", False)


def test_auto_in_a_run(bp):
    bad = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a\n```"
    temps = []

    def ask(prompt, temperature):
        temps.append(temperature)
        return bad
    row = bp.run_task(bp.parse_task(TASK, "t", 3), ask, 3, [])
    assert temps == [0.2, 0.3, 0.5] and row["tries"][0]["next_temperature_why"].startswith("the same kind")


def test_extra_tries_are_earned_by_progress(bp, monkeypatch):
    monkeypatch.delenv("PRACTICE_SELF_TESTS")
    worse = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return 0\n```"   # breaks keep
    closer = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b\n```"  # visible fails
    asked = []
    answers = [worse, worse + "\n", closer, FULL]

    def ask(prompt, temperature):
        asked.append(prompt)
        return answers[len(asked) - 1]
    row = bp.run_task(bp.parse_task(TASK, "t", 3), ask, 3, [0.2], extra=2)
    assert row["outcome"] == "built" and len(row["tries"]) == 4 and row["extra_rounds"] == [4]
    assert "tries to build: 4" in bp.summary([row])


def test_no_extra_try_when_stuck(bp):
    bad = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a\n```"
    row = bp.run_task(bp.parse_task(TASK, "t", 3), lambda p, t: bad, 3, [0.2], extra=3)
    assert len(row["tries"]) == 3 and "extra_rounds" not in row


def test_fewer_failing_tests_is_progress(bp):
    two = "FAILED test_visible.py::a - x\nFAILED test_visible.py::b - y"
    one = "FAILED test_visible.py::a - x"
    assert bp.progressed(("visible tests fail", two), ("visible tests fail", one))
    assert not bp.progressed(("visible tests fail", one), ("visible tests fail", one))
    assert bp.progressed(("breaks what worked", one), ("visible tests fail", two))
    assert not bp.progressed(("visible tests fail", one), ("no usable code", ""))


WRONG_TEST = "```python\nfrom add import add\n\ndef test_wrong():\n    assert add(1, 1, 1) == 4\n```"
NO_RUN = "```python\ndef test_uses_a_missing_name():\n    assert Thing().add(1, 2) == 3\n```"
OTHER = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b + c + 0\n```"


def test_a_change_that_fixes_none_of_her_failing_tests_is_not_kept(bp):
    row, _ = play(bp, FULL, WRONG_TEST, OTHER)        # right code, a wrong test of hers, a change anyway
    assert row["self_check"]["outcome"] == "fix not kept: it fixes none of her failing tests"
    assert row["outcome"] == "built"


def test_a_test_that_cannot_run_says_nothing_about_the_code(bp):
    row, asked = play(bp, HALF, NO_RUN)
    assert row["self_check"]["outcome"] == "her tests don't reach the code" and len(asked) == 2
    assert row["self_check"]["broken"] == ["test_uses_a_missing_name"]


def test_her_tests_get_the_given_setup_without_the_given_tests(bp):
    given = "import pytest\nfrom add import add\n\nclass Clock:\n    now = 0\n\ndef test_three():\n    assert 1\n"
    setup = bp.given_setup(given)
    assert "class Clock" in setup and "from add import add" in setup and "test_three" not in setup


def test_each_call_keeps_its_thought_and_seconds(bp, monkeypatch):
    """Her thought is kept beside her answer (44cn): her short thoughts that
    led to passing code are what she can learn to think from."""
    import io
    import json as _json
    practice = importlib.import_module("self_repair_practice")
    events = [{"choices": [{"delta": {"reasoning_content": "Read the spec once."}}]},
              {"choices": [{"delta": {"content": "```python\nx = 1\n```"}}]}]
    raw = b"".join(b"data: " + _json.dumps(e).encode() + b"\n" for e in events) + b"data: [DONE]\n"

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Resp(raw))
    answer = practice._ask_once("prime", "write x", 0.2, think=True)
    assert answer == "```python\nx = 1\n```"
    assert practice.LAST_CALL["thought"] == "Read the spec once." and practice.LAST_CALL["seconds"] >= 0
    assert set(bp.last_call("fix_")) == {"fix_thought", "fix_seconds"}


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
FILE_HALF = "```python\ndef add(a, b):\n    return a + b\n```"
FILE_FULL = "```python\ndef add(a, b):\n    return (a or 0) + (b or 0)\n```"


def test_a_whole_file_task_gets_her_tests_and_one_whole_file_fix(bp):
    asked = []
    answers = [FILE_HALF, MY_TESTS, FILE_FULL]

    def ask(prompt, temperature):
        asked.append(prompt)
        return answers[len(asked) - 1]
    row = bp.run_task(bp.parse_task(WRITE, "w", 1), ask, 3, [0.6])
    assert row["outcome"] == "built" and row["self_check"]["outcome"] == "fixed; her tests pass"
    assert "SECRET" not in "".join(asked)
    assert "test_none_counts_as_zero" in asked[2] and "Write the complete add.py again" in asked[2]
    assert "SCOPE" not in asked[2]


def test_blind_tests_are_written_without_her_code(bp, monkeypatch):
    monkeypatch.setenv("PRACTICE_SELF_TESTS_BLIND", "1")
    row, asked = play(bp, HALF, MY_TESTS, FULL)
    assert "return a + b + c" not in asked[1] and "None counts as 0" in asked[1]
    assert "return a + b + c" in asked[2]                        # the fix still works on her code
    assert row["outcome"] == "built"
