"""The tries at one fix (a0aw.14): what she is asked after a try that failed."""
from gaia_common.utils.codemind_rounds import FixRounds, made_progress

CODE = "def f(x):\n    a = 1\n    b = 2\n    return a\n"


def patch(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


def rounds(**kw):
    return FixRounds("f is wrong", CODE, make_prompt=lambda issue, code: f"ISSUE {issue}\nCODE\n{code}",
                     show=lambda c: c, **kw)


class Mind:
    def __init__(self, *answers):
        self.answers, self.prompts, self.temps = list(answers), [], []

    def __call__(self, prompt, temp):
        self.prompts.append(prompt)
        self.temps.append(temp)
        return self.answers.pop(0)


def report(line, error, n=1):
    return f"tests/test_m.py:{line}: in test_f\n    assert f(1)\nE   {error}\n" + "FAILED tests/test_m.py::test_f\n" * n


def test_a_failed_try_is_shown_and_temperatures_follow():
    r, mind = rounds(temps=[0.6, 0.7]), Mind(patch("    b = 2", "    b = 3"), patch("    return a", "    return x"), "CANNOT_FIX: no")
    assert "b = 3" in r.propose(mind)
    r.failed("tests still fail", "1 failed", report(5, "AssertionError"))
    assert "return x" in r.propose(mind)
    assert "    b = 3" in mind.prompts[1] and "It applied, but the test still fails" in mind.prompts[1]
    r.failed("rejected", "Validation failed: ruff")
    assert r.propose(mind) is None and r.outcome == "declined"
    assert "wasn't kept: Validation failed: ruff" in mind.prompts[2]
    assert mind.temps == [0.6, 0.7, 0.7]


def test_a_patch_that_doesnt_apply_goes_back_with_why():
    r, mind = rounds(), Mind(patch("nothing like it", "x"), patch("    return a", "    return x"))
    assert r.propose(mind) is None and r.outcome == "patch didn't apply"
    assert r.propose(mind)
    assert "It didn't apply: block 1" in mind.prompts[1]


def test_a_repeat_is_named_and_asked_once_more():
    same = patch("    b = 2", "    b = 3")
    r, mind = rounds(), Mind(same, same, patch("    return a", "    return x"))
    r.propose(mind)
    r.failed("tests still fail", "", report(5, "AssertionError"))
    assert "return x" in r.propose(mind)
    assert "same change as your try 1" in mind.prompts[2] and r.repeats == [2]


def test_a_patch_that_got_further_is_built_on():
    r, mind = rounds(), Mind(patch("    b = 2", "    b = 3"), patch("    b = 3", "    b = 4"))
    r.has_test("def test_f(): ...", report(5, "AssertionError: first"))
    r.propose(mind)
    assert "def test_f()" in mind.prompts[0] and "AssertionError: first" in mind.prompts[0]
    r.failed("tests still fail", "", report(9, "AssertionError: second"))
    assert "b = 4" in r.propose(mind)
    assert "it fixed:\n- AssertionError: first" in mind.prompts[1]
    assert "b = 3" in mind.prompts[1].split("CODE")[1] and "second" in mind.prompts[1]
    assert r.built_on == [1] and r.original == CODE


def test_not_built_on_without_a_failing_test_or_when_it_broke_something():
    for has_test, after in ((False, report(9, "X")), (True, report(9, "X", n=2)), (True, report(3, "X"))):
        r, mind = rounds(), Mind(patch("    b = 2", "    b = 3"))
        if has_test:
            r.has_test("t", report(5, "AssertionError"))
        r.propose(mind)
        r.failed("tests still fail", "", after)
        assert r.base == CODE and r.built_on == []


def test_progress_reads_both_report_formats():
    assert made_progress(report(5, "A"), report(9, "A")) and not made_progress(report(9, "A"), report(5, "B"))
    long = "tests/test_m.py:{}: AssertionError\nFAILED x\n"
    assert made_progress(long.format(5), long.format(9)) and not made_progress(long.format(9), long.format(5))


def test_no_mind_is_not_a_try():
    r = rounds()
    assert r.propose(Mind(None)) is None and r.outcome == "no mind" and r.history == []
