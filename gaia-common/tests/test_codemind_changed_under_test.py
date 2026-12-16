"""What the failing tests run that her edit changed, for her next try (2026-12-15)."""
from gaia_common.utils.codemind_edit import changed_under_test, facts_about, read_scope, units

ORIGINAL = '''class Empty(Exception):
    pass


class Jar:
    def __init__(self):
        self._n = 0

    def put(self, k):
        self._n += k

    def take(self, k):
        if self._n < k:
            raise Empty()
        self._n -= k

    def count(self):
        return self._n


def label(jar):
    return f"{jar.count()} sweets"
'''

HERS = ORIGINAL.replace("        if self._n < k:\n            raise Empty()\n", "        pass\n").replace(
    "    def put(self, k):\n        self._n += k", "    def put(self, k, note=''):\n        self._n += k").replace(
    'return f"{jar.count()} sweets"', 'print(jar.count())')

TESTS = '''import pytest
from jar import Jar, Empty, label

def make():
    j = Jar()
    j.put(3)
    return j

def test_take():
    j = make()
    with pytest.raises(Empty):
        j.take(5)

def test_label():
    assert label(make()) == "3 sweets"
'''

REPORT = '''test_keep.py:11: in test_take
    with pytest.raises(Empty):
E   Failed: DID NOT RAISE Empty
FAILED test_keep.py::test_take - Failed: DID NOT RAISE Empty
'''


def test_the_changed_function_the_test_runs_comes_first_with_what_it_lost():
    text = changed_under_test(ORIGINAL, HERS, REPORT, TESTS, original_passed=True)
    assert text.startswith("The original code passed these tests.")
    assert "Jar.take: the original raises Empty; yours never does" in text
    assert text.index("Jar.take, yours") < text.index("Jar.put, yours")   # put runs too, via make()
    assert "label" not in text            # test_label didn't fail: not shown


def test_a_lost_return_is_said():
    report = "E   AssertionError: assert None == '3 sweets'\nFAILED test_keep.py::test_label - AssertionError\n"
    text = changed_under_test(ORIGINAL, HERS, report, TESTS)
    assert "label: the original returns a value; yours never returns one" in text
    assert text.startswith("Of what the failing tests run")


def test_nothing_to_say():
    assert changed_under_test(ORIGINAL, ORIGINAL, REPORT, TESTS) == ""
    assert changed_under_test(ORIGINAL, "def broken(:", REPORT, TESTS) == ""


def test_what_does_not_fit_is_named():
    text = changed_under_test(ORIGINAL, HERS, REPORT, TESTS, limit=10)
    assert "Also changed, not shown: Jar.put" in text


def test_a_dropped_parameter_is_said():
    old, new = units("def f(a, b):\n    return a\n")["f"], units("def f(a):\n    return a\n")["f"]
    assert facts_about("f", old, new) == ["f: yours no longer takes b"]


def test_prose_in_scope_is_not_names():
    s = read_scope("SCOPE: change Balancer class methods to support weights, limits, gentle removals.")
    assert "to" not in s.change and "support" not in s.change and "Balancer" in s.change
    s = read_scope("SCOPE: change Bank.open(), withdraw; add Bank.close")
    assert s.change == ["Bank.open", "withdraw"] and s.add == ["Bank.close"]
