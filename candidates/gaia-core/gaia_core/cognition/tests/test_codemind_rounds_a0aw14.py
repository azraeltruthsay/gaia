"""a0aw.14: the sleep cycle runs the practised setup, and a wake leaves nothing
unproven behind."""
from types import SimpleNamespace

import pytest

from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler, TaskInterruptedError

ORIGINAL = "def f():\n    a = 1\n    return a\n"
ROUNDS = {"max": 3, "temperatures": [0.6, 0.6, 0.7], "adapter": "prime_thinking_v3"}


def patch(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


def fail(line=5):
    return {"ok": False, "service": "gaia-core", "paths": [], "summary": "1 failed",
            "output": f"tests/t.py:{line}: in test_f\nE   assert 1 == 3\nFAILED tests/t.py::test_f"}


PASS = {"ok": True, "service": "gaia-core", "paths": [], "summary": "4 passed"}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path / "candidates" / "gaia-core"
    target = root / "gaia_core" / "mod.py"
    target.parent.mkdir(parents=True)
    target.write_text(ORIGINAL)
    monkeypatch.setenv("CODEMIND_CHANGELOG_PATH", str(tmp_path / "changelog.jsonl"))
    monkeypatch.setenv("CODEMIND_ATTEMPTS_DIR", str(tmp_path / "attempts"))
    from gaia_common.utils import codemind_detector, codemind_issues, codemind_tests
    queue = [{"issue_type": "import_error", "file_path": str(target), "description": "f is wrong", "n": n}
             for n in (1, 2)]
    back = []
    monkeypatch.setattr(codemind_issues, "detections", lambda limit=3: [])
    monkeypatch.setattr(codemind_detector, "consume_detections", lambda limit=3: queue[:limit])
    monkeypatch.setattr(codemind_detector, "requeue_detections", lambda ds: back.extend(ds) or len(ds))
    import gaia_core.cognition.thought_seed as ts
    monkeypatch.setattr(ts, "list_unreviewed_seeds", lambda: [])
    s = SleepTaskScheduler.__new__(SleepTaskScheduler)
    s.config = SimpleNamespace(constants={"CODEMIND": {
        "enabled": True, "dry_run": False, "self_deploy": False, "rounds": dict(ROUNDS),
        "write_regression_test": False, "replay_check": False,
        "validation": {"py_compile": True, "ruff": False, "ast_parse": True, "pytest": True}}})
    s.check_interrupted = lambda: None
    return SimpleNamespace(s=s, target=target, tests=codemind_tests, mp=monkeypatch, queue=queue, back=back,
                           root=root, prompts=[])


def answers(env, *texts):
    left = list(texts)

    def think(prompt, temp, rc, close=""):
        env.prompts.append(prompt)
        return left.pop(0)
    env.s._codemind_think = think


def test_three_rounds_each_told_what_went_wrong(setup):
    env = setup
    del env.queue[1]
    answers(env, patch("not there", "x"), patch("    a = 1", "    a = 2"), patch("    a = 1", "    a = 3"))
    results = [fail(), PASS]
    env.mp.setattr(env.tests, "run_test_step", lambda path, **kw: results.pop(0))
    env.s._run_codemind_cycle()
    assert env.target.read_text() == ORIGINAL.replace("a = 1", "a = 3")
    assert "It didn't apply" in env.prompts[1] and "assert 1 == 3" in env.prompts[2]
    assert env.s._codemind_unproven == {}


def test_rejected_by_validation_goes_back_with_the_reason(setup):
    env = setup
    del env.queue[1]
    answers(env, patch("    a = 1", "    a = ("), patch("    a = 1", "    a = 3"))
    env.mp.setattr(env.tests, "run_test_step", lambda path, **kw: PASS)
    env.s._run_codemind_cycle()
    assert "Validation failed" in env.prompts[1]
    assert "a = 3" in env.target.read_text()


def test_original_stays_when_every_round_fails_and_the_rest_wait(setup):
    env = setup
    answers(env, *[patch("    a = 1", f"    a = {n}") for n in (2, 3, 4)])
    env.mp.setattr(env.tests, "run_test_step", lambda path, **kw: fail())
    env.s._run_codemind_cycle()
    assert env.target.read_text() == ORIGINAL and len(env.prompts) == 3
    assert [d["n"] for d in env.back] == [2]   # the change limit ended the cycle: not lost


def test_woken_while_a_patch_is_unproven(setup):
    env = setup
    answers(env, patch("    a = 1", "    a = 2"))

    def woken(path, **kw):
        assert "a = 2" in env.target.read_text()
        raise TaskInterruptedError("wake")
    env.mp.setattr(env.tests, "run_test_step", woken)
    with pytest.raises(TaskInterruptedError):
        env.s._run_codemind_cycle()
    assert env.target.read_text() == ORIGINAL
    assert [d["n"] for d in env.back] == [1, 2]


def test_her_test_comes_before_her_fix_and_a_wake_removes_it(setup):
    env = setup
    env.s.config.constants["CODEMIND"]["write_regression_test"] = True
    test = env.root / "test_new.py"

    def write(*a, **kw):
        test.write_text("def test_f(): assert f() == 3")
        env.s._codemind_test_report = fail()["output"]
        return test
    env.s._codemind_write_regression_test = write

    def think(prompt, temp, rc, close=""):
        env.prompts.append(prompt)
        raise TaskInterruptedError("wake")
    env.s._codemind_think = think
    with pytest.raises(TaskInterruptedError):
        env.s._run_codemind_cycle()
    assert "def test_f(): assert f() == 3" in env.prompts[0] and "assert 1 == 3" in env.prompts[0]
    assert not test.exists()


class Prime:
    """Streams chunks the way the client does; `held` per request."""
    def __init__(self, text, held=(True,)):
        self.text, self.held, self.calls, self.closed = text, list(held), [], 0

    def create_chat_completion_with_adapter(self, adapter_name, **kw):
        self.calls.append((adapter_name, kw))
        try:
            for ch in self.text:
                yield {"choices": [{"delta": {"content": ch}}]}
            yield {"choices": [{"message": {"content": self.text}}]}
        finally:
            self.closed += 1

    def adapter_held(self, name):
        return self.held.pop(0)


def _thinker(prime):
    s = SleepTaskScheduler.__new__(SleepTaskScheduler)
    s.model_pool = SimpleNamespace(models={"prime": prime})
    s.check_interrupted = lambda: None
    s._codemind_current, s._codemind_deferred, s._codemind_unavailable = {"d": 1}, [], False
    return s


def test_she_thinks_first_and_only_the_answer_comes_back():
    prime = Prime("hm</think>\nanswer")
    assert _thinker(prime)._codemind_think("p", 0.6, ROUNDS) == "answer"
    name, kw = prime.calls[0]
    assert name == "prime_thinking_v3" and kw["stream"] and kw["max_tokens"] == 5120
    assert kw["chat_template_kwargs"]["thinking_budget"] == 3072


def test_an_answer_without_the_adapter_is_asked_again():
    prime = Prime("x", held=(False, True))
    assert _thinker(prime)._codemind_think("p", 0.6, ROUNDS) == "x" and len(prime.calls) == 2
    s = _thinker(Prime("x", held=(False, False, False)))
    assert s._codemind_think("p", 0.6, ROUNDS) is None and s._codemind_deferred == [{"d": 1}]


def test_a_wake_stops_her_mid_thought():
    prime = Prime("x" * 1000)
    s, seen = _thinker(prime), []

    def check():
        seen.append(1)
        if len(seen) == 3:
            raise TaskInterruptedError("wake")
    s.check_interrupted = check
    with pytest.raises(TaskInterruptedError):
        s._codemind_think("p", 0.6, ROUNDS)
    assert prime.closed == 1 and len(seen) == 3 and s._codemind_deferred == []


# r5z1: a correct fix thrown away three times because her own test was wrong
WRONG_TEST = "from gaia_core.mod import f\n\n\ndef test_f():\n    assert f() == 4\n"
RIGHT_TEST = WRONG_TEST.replace("4", "3")


def _own_test(env, recheck, on_original="1 failed in 0.01s"):
    """Her fix (a = 3) is right; the test she wrote first expects 4."""
    env.s.config.constants["CODEMIND"]["write_regression_test"] = True
    env.mp.setenv("GAIA_REPO_ROOT", str(env.root.parent.parent))
    del env.queue[1]
    test = env.root / "tests" / "test_codemind_x_1.py"
    test.parent.mkdir()
    env.asked = []

    def write(*a, **kw):
        test.write_text(WRONG_TEST)
        env.s._codemind_test_report = "tests/test_codemind_x_1.py:5: in test_f\nE   assert 1 == 4\nFAILED tests/test_codemind_x_1.py::test_f"
        return test
    env.s._codemind_write_regression_test = write

    def think(prompt, temp, rc, close=""):
        if "One of the two is wrong" in prompt:
            env.asked.append(prompt)
            return recheck
        env.prompts.append(prompt)
        return patch("    a = 1", "    a = 3")
    env.s._codemind_think = think

    def step(path, extra=None, **kw):
        if "== 3" in test.read_text():
            return PASS
        return {"ok": False, "service": "gaia-core", "paths": [], "summary": "1 failed, 4 passed",
                "output": "tests/test_codemind_x_1.py:5: in test_f\nE   assert 3 == 4\n"
                          "FAILED tests/test_codemind_x_1.py::test_f - assert 3 == 4"}
    env.mp.setattr(env.tests, "run_test_step", step)

    def alone(service, paths, **kw):
        assert env.target.read_text() == ORIGINAL   # proved against the unfixed code
        return {"ok": False, "summary": on_original, "output": "E   assert 1 == 3\nFAILED t.py::test_f"}
    env.mp.setattr(env.tests, "run_tests", alone)
    return test


def test_a_right_fix_survives_her_wrong_test(setup):
    env = setup
    test = _own_test(env, RIGHT_TEST)
    env.s._run_codemind_cycle()
    assert "a = 3" in env.target.read_text() and "== 3" in test.read_text()
    assert len(env.asked) == 1 and "assert 3 == 4" in env.asked[0]
    assert "The tests are correct" not in env.prompts[1]


@pytest.mark.parametrize("recheck, on_original", [
    ("TEST_OK", "1 failed"), (None, "1 failed"),
    (RIGHT_TEST, "1 passed"),                        # proves nothing about the bug
    (RIGHT_TEST, "1 error during collection"),
    ("def test_f():\n    assert False\n", "1 failed"),   # never calls the module
])
def test_an_unproven_new_test_never_lets_a_fix_through(setup, recheck, on_original):
    env = setup
    _own_test(env, recheck, on_original)
    env.s._run_codemind_cycle()
    assert env.target.read_text() == ORIGINAL


def test_only_her_own_test_can_be_doubted():
    from gaia_common.utils.codemind_rounds import only_failure_in
    mine = "FAILED tests/test_codemind_x_1.py::test_f - assert"
    assert only_failure_in(mine, "/r/tests/test_codemind_x_1.py")
    assert not only_failure_in(mine + "\nFAILED tests/test_mod.py::test_g", "test_codemind_x_1.py")
    assert not only_failure_in("", "test_codemind_x_1.py")


def test_with_tools_she_names_the_scope_and_puts_in_a_whole_function(setup):
    """nr5h: CODEMIND.rounds.tools. A quote that isn't in the file can't sink
    a fix: she writes the function, and it goes in by name."""
    env = setup
    del env.queue[1]
    env.s.config.constants["CODEMIND"]["rounds"]["tools"] = True
    closes = []
    left = ["SCOPE: change f\nTOOL: patch\n" + patch("    a = 9", "    a = 3"),
            "SCOPE: change f\nTOOL: functions\n```python\ndef f():\n    a = 3\n    return a\n```\n"]

    def think(prompt, temp, rc, close=""):
        env.prompts.append(prompt)
        closes.append(close)
        return left.pop(0)
    env.s._codemind_think = think
    env.mp.setattr(env.tests, "run_test_step", lambda path, **kw: PASS)
    env.s._run_codemind_cycle()
    assert env.target.read_text() == ORIGINAL.replace("a = 1", "a = 3")
    assert "SCOPE:" in env.prompts[0] and "- functions:" in env.prompts[0]
    assert "It didn't apply" in env.prompts[1] and "SCOPE, TOOL" in env.prompts[1]
    assert closes and all("SCOPE, TOOL" in c for c in closes)


def test_with_tools_a_long_file_is_folded_around_her_focus():
    from gaia_common.utils.codemind_engine import CodeMindEngine
    src = "".join(f"def f{i}(x):\n" + "".join(f"    x += {j}\n" for j in range(30)) + "    return x\n\n\n"
                  for i in range(40))
    rounds = SleepTaskScheduler._codemind_rounds(
        CodeMindEngine, {"rounds": dict(ROUNDS, tools=True)}, {"metadata": {"symbol": "f7"}},
        "gaia_core/m.py", "f7 is wrong", src, src)
    prompt = rounds._prompt()
    assert "def f7(x):\n    x += 0" in prompt and "lines folded: f8" in prompt and "Parts of the code are folded" in prompt
    rounds._read("SCOPE: change f7, f12\nTOOL: functions\n```python\ndef f7(x):\n    return 0\n```\n")
    assert rounds.patched is not None and "def f7(x):\n    return 0\n" in rounds.patched
    assert "def f12(x):\n    x += 0" in rounds._prompt()   # named in her scope: shown next time
