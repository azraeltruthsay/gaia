"""Several tries at one fix: what CodeMind asks after a try that failed.

Worked out in self-repair practice (8jmj, 2026-12): with one plain try she
fixed 1 of 12 known bugs; thinking first, three rounds, patches placed by a
near match, building on a patch that got further, and being told when a try
repeats an earlier one made it 7 of 12. Practice (scripts/self_repair_practice.py)
and the sleep cycle (sleep_task_scheduler) both use this module, so what is
practised is what runs. Standard library only: practice loads it on the host.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence

# Said where her thought is cut: the format rule at the end of the prompt fades
# over 3000 tokens of thinking.
CLOSE_LINE = "That's my thinking time. Now the patch, as SEARCH/REPLACE blocks only:"


TEST_CLOSE_LINE = "That's my thinking time. Now the complete test module, as Python only:"
TESTS_RIGHT = "The tests are correct; fix the code, not the tests."


def only_failure_in(report: str, test_file: str) -> bool:
    """Whether every failing test of a pytest report is in this file."""
    failed = re.findall(r"^(?:FAILED|ERROR) (\S+?)(?:::|\s|$)", report or "", re.M)
    return bool(failed) and all(f.rsplit("/", 1)[-1] == test_file.rsplit("/", 1)[-1] for f in failed)


def failure_lines(out: str) -> str:
    """The lines of a pytest report that say what went wrong."""
    keep = [ln for ln in (out or "").splitlines()
            if ln.startswith(("E ", ">", "FAILED")) or re.match(r"^\S+\.py:\d+:", ln)]
    return "\n".join(keep[-25:])[:2500]


def first_error(failure: str) -> str:
    """The first error line of a failure: what fails first."""
    for ln in (failure or "").splitlines():
        if ln.startswith("E "):
            return ln[1:].strip()[:200]
    return (failure or "").strip().splitlines()[0][:200] if (failure or "").strip() else ""


# "tests/x.py:12: AssertionError" (pytest's long report, practice) or
# "tests/x.py:12: in test_name" (--tb=short, the candidate's test runner).
_FAIL_AT = re.compile(r"^(\S+\.py):(\d+): (?:in test_|\w*(?:Error|Exception))", re.M)


def made_progress(before: str, after: str) -> bool:
    """Whether a patch that applied moved the failure forward. Fewer failing
    tests is progress; more is not. With the same number, the failing check
    must sit later in the same test file: a new error at an earlier line is
    a check that passed before and fails now (run 12, 0ab4380: a patch that
    broke the __pycache__ check counted as progress because the first error
    changed). When the location can't be read, a changed first error counts."""
    n_before = len(re.findall(r"^FAILED ", before or "", re.M))
    n_after = len(re.findall(r"^FAILED ", after or "", re.M))
    if n_before != n_after:
        return n_after < n_before
    at_before, at_after = _FAIL_AT.search(before or ""), _FAIL_AT.search(after or "")
    if at_before and at_after and at_before.group(1) == at_after.group(1):
        return int(at_after.group(2)) > int(at_before.group(2))
    return first_error(after) != first_error(before)


def change_key(answer: str, patched: Optional[str]) -> str:
    """What a try changed, for spotting a repeat: the patched code when it
    applied (so whitespace or a reworded SEARCH doesn't hide a repeat), else
    the answer with blank space ignored."""
    return patched if patched is not None else "unapplied:" + " ".join((answer or "").split())


def _result(outcome: str, why: str) -> str:
    if outcome == "declined":
        return "You declined. Make your best fix from the test output above."
    if outcome == "patch didn't apply":
        return f"It didn't apply: {why}"
    if outcome == "rejected":
        return f"It applied, but it wasn't kept: {why}"
    return f"It applied, but the test still fails:\n{why}"


def retry_prompt(prompt: str, history: list, same_as: int = 0, tests: str = TESTS_RIGHT,
                 tools: bool = False) -> str:
    """The next try, as one fresh prompt: the task with the code as before, her
    earlier tries (the last in full, older ones in a line) and the rules again.
    One prompt, not a growing conversation: by round 3 of a conversation she
    copied SEARCH lines from her own answers and drifted into asking which
    approach to take. `history` is [(answer, outcome, why)], oldest first.
    `same_as`: the earlier try the last one repeats exactly (8jmj, run 14:
    in 3 of 4 unfixed cases she sent the same patch again)."""
    def first_line(w):
        w = (w or "").strip()
        return w.splitlines()[0][:160] if w else ""
    older = "".join(f"- try {n}: {o}: {first_line(w)}\n" for n, (_, o, w) in enumerate(history[:-1], 1))
    answer, outcome, why = history[-1]
    return (f"{prompt}\n\n"
            + (f"--- Earlier tries that failed ---\n{older}" if older else "")
            + f"--- Your last try ---\n{answer.strip()[:3000]}\n--- Result ---\n"
            + (f"It makes the same change as your try {same_as}, so it fails the same way.\n" if same_as else "")
            + f"{_result(outcome, why or '')}\n\n"
            "The code above is unchanged: no earlier patch was kept. Write a different fix.\n"
            + ("- Answer with SCOPE, TOOL and the whole edit; a patch copies its SEARCH lines from the code "
               "above, not from your earlier tries.\n" if tools else
               "- Copy every SEARCH line exactly from the code above, not from your earlier tries.\n")
            + f"- {tests}\n"
            + ("- Reply with SCOPE, TOOL and the edit only: no questions, no options, no explanation." if tools else
               "- Reply with SEARCH/REPLACE blocks only: no questions, no options, no explanation."))


class FixRounds:
    """The tries at one fix in the live loop. propose() gives the whole new file,
    or None with `outcome` and `why`; the caller checks it and reports a failure
    with failed(). Nothing here writes a file."""

    def __init__(self, issue: str, original: str, make_prompt: Callable[[str, str], str],
                 show: Callable[[str], Optional[str]], temps: Sequence[float] = (0.6,),
                 fuzzy: bool = True, build_on: bool = True, tools: bool = False):
        self.issue, self.make_prompt, self.show = issue, make_prompt, show
        self.temps, self.fuzzy, self.build_on = list(temps) or [0.6], fuzzy, build_on
        self.original = self.base = original
        self.test_src = self.base_failure = ""
        self.done: List[str] = []
        self.history: list = []
        self.seen: dict = {}
        self.round = 0
        # Set by the caller when a try failed only on the test she wrote
        # herself: asked when she then sends the same fix again. True means
        # that test was wrong and has been replaced, so the fix deserves
        # another run (r5z1).
        self.recheck_test: Optional[Callable[[], bool]] = None
        self.answer, self.outcome, self.why = "", "", ""
        self.patched: Optional[str] = None
        self.repeats: List[int] = []
        self.test_rewritten = False
        self.built_on: List[int] = []
        # nr5h: she names the scope and picks the tool (codemind_edit); what
        # she names or writes is kept in focus when a long file is folded.
        self.tools = tools
        self.focus: set = set()
        self.tool, self.notes = "", []

    @property
    def close_line(self) -> str:
        if self.tools:
            from gaia_common.utils.codemind_edit import CLOSE_LINE as EDIT_CLOSE
            return EDIT_CLOSE
        return CLOSE_LINE

    def has_test(self, source: str, failure: str) -> None:
        """A test that fails on the original, and how: shown to her, and what
        progress is measured from."""
        self.test_src, self.base_failure = source.strip()[:2500], failure_lines(failure)

    def _prompt(self) -> str:
        text = self.issue
        if self.done:
            text += ("\n\nYour earlier patch is kept in the code below; it fixed:\n"
                     + "".join(f"- {d}\n" for d in self.done))
        if self.base_failure:
            text += f"\n\nMake this test pass. What fails now:\n{self.base_failure}"
        if self.test_src:
            text += f"\n\nThe failing test:\n{self.test_src}"
        return self.make_prompt(text, self.show(self.base) or "")

    def _tests(self) -> str:
        if not self.test_src:
            return TESTS_RIGHT
        return ("The module's own tests are correct. The new test shown above was written from the "
                "problem's description, before any fix.")

    def _read(self, answer: str) -> None:
        from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks
        self.answer, self.patched = answer, None
        if answer.strip().startswith("CANNOT_FIX"):
            self.outcome, self.why = "declined", answer.strip()[:300]
            return
        if self.tools:
            from gaia_common.utils.codemind_edit import read_answer
            edit = read_answer(answer, self.base, fuzzy=self.fuzzy)
            self.patched, self.tool, self.notes = edit.code, edit.tool, edit.notes
            self.focus |= edit.scope.names | set(edit.wrote)
            self.outcome, self.why = ("", "") if edit.code is not None else ("patch didn't apply", edit.why)
            return
        blocks, err = parse_patch_blocks(answer)
        if not err:
            self.patched, err = apply_patch(self.base, blocks, fuzzy=self.fuzzy)
        self.outcome, self.why = ("", "") if self.patched is not None else ("patch didn't apply", str(err))

    def propose(self, ask: Callable[[str, float], Optional[str]]) -> Optional[str]:
        """One round. ask(prompt, temperature) is her answer, or None when no
        mind could answer (outcome "no mind"). A try that changes the same as an
        earlier one is named and asked again once; a second repeat stands."""
        self.round += 1
        temp = self.temps[min(self.round, len(self.temps)) - 1]
        prompt = self._prompt()
        answer = ask(retry_prompt(prompt, self.history, tests=self._tests(), tools=self.tools)
                     if self.history else prompt, temp)
        if answer is None:
            self.outcome, self.why, self.patched = "no mind", "no mind could answer", None
            return None
        self._read(answer)
        same = self.seen.get(change_key(self.answer, self.patched)) if self.outcome != "declined" else None
        if same:
            self.repeats.append(self.round)
            recheck, self.recheck_test = self.recheck_test, None
            if recheck is not None and self.patched is not None and recheck():
                return self.patched
            _, outcome, why = self.history[same - 1]
            answer = ask(retry_prompt(prompt, [*self.history, (self.answer, outcome, why)], same_as=same,
                                      tests=self._tests(), tools=self.tools), temp)
            if answer is not None:
                self._read(answer)
        if self.patched is None and self.outcome == "patch didn't apply":
            self._note()
        return self.patched

    def _note(self) -> None:
        self.history.append((self.answer, self.outcome, self.why))
        self.seen.setdefault(change_key(self.answer, self.patched), len(self.history))

    def failed(self, outcome: str, why: str, report: str = "") -> None:
        """The proposed file wasn't kept. `report` is the test report when its
        tests failed: if it got further than before, the next round starts
        from it (what is proposed is still checked against the original)."""
        now = failure_lines(report)
        self.outcome, self.why = outcome, (now or why)[:800]
        if self.patched is not None and report:
            # What the failing test runs that her patch changed, as diffs: given
            # only the failure she sent the same code again (2026-12-15).
            from gaia_common.utils.codemind_edit import changed_under_test
            shown = changed_under_test(self.base, self.patched, report, self.test_src, limit=1500)
            if shown:
                self.why += "\n\n" + shown
        self.recheck_test = None
        if (self.build_on and self.patched is not None and now and self.base_failure
                and self.show(self.patched) and made_progress(self.base_failure, now)):
            self.done.append(first_error(self.base_failure))
            self.base, self.base_failure = self.patched, now
            self.history, self.seen = [], {}
            self.built_on.append(self.round)
            return
        self._note()
