"""The build practice scorer (nr5h), with made-up answers in place of hers."""
import importlib.util
import json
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


def test_how_close_an_answer_came(bp, tmp_path, capsys):
    for text, tid, answers in ((WRITE, "w", ["def add(a, b):\n    return 0", "def add(a, b):\n    return a + b"]),
                               (CHANGE, "c", ["def add(a, b, c):\n    return a + b + c"])):
        level = tmp_path / "tasks" / f"level{1 if tid == 'w' else 3}"
        level.mkdir(parents=True)
        (level / f"{tid}.task").write_text(text)
        said = [patch("def add(a, b):\n    return a + b", a) if tid == "c" else block(a) for a in answers]
        with open(tmp_path / "r.jsonl", "a") as fh:
            fh.write(json.dumps({"id": tid, "outcome": "x", "tries": [{"answer": a} for a in said]}) + "\n")
    assert bp.near(tmp_path, [tmp_path / "r.jsonl"]) == {1: [0.5], 3: [0.0]}   # breaking what worked counts nothing
    assert "L1 w: 0 -> 1 of 2" in capsys.readouterr().out


def test_a_task_must_be_whole(bp):
    with pytest.raises(ValueError, match="hidden"):
        bp.parse_task(WRITE.replace("=== hidden", "=== visible"))
    with pytest.raises(ValueError, match="start and keep"):
        bp.parse_task(CHANGE.replace("=== keep", "=== hidden"))


@pytest.fixture
def pool(tmp_path):
    for level in (1, 2):
        (tmp_path / "tasks" / f"level{level}").mkdir(parents=True)
        for n in range(9):
            (tmp_path / "tasks" / f"level{level}" / f"t{level}{n}.task").write_text(WRITE)
    return tmp_path


def test_a_draw_is_apart_per_level_and_repeatable(bp, pool):
    d = bp.draw(pool, "v1", exam=3, practice=4, seed=7)
    assert not set(d["exam"]) & set(d["practice"])
    for level in "12":
        assert sum(i[1] == level for i in d["exam"]) == 3 and sum(i[1] == level for i in d["practice"]) == 4
    again = bp.draw(pool, "v2", exam=3, practice=4, seed=7)
    assert again["exam"] == d["exam"] and bp.load_draws(pool)["v1"] == d
    with pytest.raises(ValueError, match="already"):
        bp.draw(pool, "v1")


def test_no_exam_on_what_was_practised(bp, pool):
    for seed in range(20):
        a = bp.draw(pool, f"a{seed}", exam=3, practice=3, seed=seed)
        b = bp.draw(pool, f"b{seed}", start=f"a{seed}", exam=3, practice=2, seed=seed + 50)
        assert not set(b["exam"]) & (set(a["practice"]) | set(b["practice"]))
    assert bp.practised(bp.load_draws(pool), "b0") >= set(bp.load_draws(pool)["a0"]["practice"])


def test_a_used_up_pool_is_refused_not_reused(bp, pool):
    bp.draw(pool, "a", exam=2, practice=7, seed=1)
    with pytest.raises(ValueError, match="never practised"):
        bp.draw(pool, "b", start="a", exam=3, practice=1)
    with pytest.raises(ValueError, match="no draw"):
        bp.draw(pool, "c", start="unknown")
    assert bp.draw(pool, "d", exam=3, practice=1)["start"] == "untrained"


def test_a_stream_that_breaks_is_not_her_answer():
    sys.path.insert(0, str(SCRIPT.parent))
    import self_repair_practice as practice
    part = [b'data: {"choices": [{"delta": {"reasoning_content": "hm"}}]}',
            b'data: {"choices": [{"delta": {"content": "def f("}}]}']
    assert practice._read_stream(part + [b"data: [DONE]"])["choices"][0]["message"]["content"] == "hm</think>def f("
    with pytest.raises(ConnectionError, match="ended early"):
        practice._read_stream(part)


def test_a_retry_carries_the_end_of_her_last_thought_when_asked(bp, monkeypatch):
    task = {"file": "app.py"}
    history = [("```python\nx = 1\n```", "visible tests fail", "FAILED test_x")]
    monkeypatch.delenv("PRACTICE_CARRY_THOUGHT", raising=False)
    assert "Your thinking" not in bp.retry_prompt("Task.", task, history, thought="I think x is 2.")
    monkeypatch.setenv("PRACTICE_CARRY_THOUGHT", "1")
    p = bp.retry_prompt("Task.", task, history, thought="I think x is 2.")
    assert p.index("Your thinking") < p.index("Your last try") and "I think x is 2." in p
    assert "Your thinking" not in bp.retry_prompt("Task.", task, history, thought="")


def test_a_long_thought_keeps_its_end(bp, monkeypatch):
    monkeypatch.setenv("PRACTICE_THOUGHT_CHARS", "100")
    thought = "restating the task\n" * 50 + "the first file keeps its plain name"
    out = bp.carried(thought)
    assert out.startswith("(the first part is left out)") and out.endswith("plain name")
    assert len(out) < 140
