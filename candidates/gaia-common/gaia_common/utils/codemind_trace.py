"""Which lines of a changed file the tests that existed before the change run
(z4k8).

2026-12-18: CodeMind changed get_model_for_role's last-resort fallback to
return a role name instead of a model. Every test she ran passed, because none
of them reached that fallback, and her own new test encoded the wrong
contract. A test she writes with a fix can't judge it: it shows only what she
believes. The tests that were there before can, if they run the lines she
changed.

Two halves:
  - in the CodeMind cycle: changed_lines(original, proposed) and, from the test
    report, the lines that ran (lines_run) and those no earlier test reached
    (unjudged);
  - inside the throwaway test container, a pytest plugin (-p
    gaia_common.utils.codemind_trace) that records the lines of one file run
    by every test except the excluded one (hers), and prints them at the end.
    It traces only frames of that file, so the rest of the run is not slowed.

Configured by env: GAIA_TRACE_FILE (a path suffix such as
gaia_core/models/_model_pool_impl.py), GAIA_TRACE_EXCLUDE (a test path suffix,
optional).
"""

from __future__ import annotations

import difflib
import os
import re
import sys
import threading
from typing import Iterable, List, Optional, Set

MARKER = "GAIA_TRACE_LINES:"
_SUFFIX_RE = re.compile(r"^(?:gaia_core|gaia_common|tests)/[\w/]+\.py$")


def valid_suffix(path: str) -> bool:
    return bool(_SUFFIX_RE.match(path or "")) and ".." not in path


# ── in the CodeMind cycle ──────────────────────────────────────────────

def _code(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def changed_lines(original: str, proposed: str) -> List[int]:
    """1-based line numbers, in `proposed`, of the code lines added or changed
    (blank lines and comments left out: no test runs them)."""
    new = proposed.splitlines()
    out: List[int] = []
    sm = difflib.SequenceMatcher(a=original.splitlines(), b=new, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            out += [j + 1 for j in range(j1, j2) if _code(new[j])]
    return out


def lines_run(output: str) -> Optional[Set[int]]:
    """The lines the plugin reported, or None when it reported nothing (the
    plugin didn't load, or the run broke before the end)."""
    for ln in reversed((output or "").splitlines()):
        if ln.startswith(MARKER):
            body = ln[len(MARKER):].strip()
            return {int(x) for x in body.split(",") if x.strip().isdigit()}
    return None


def _statement_lines(source: str, lines: Iterable[int]) -> Set[int]:
    """Lines whose code ran as part of a multi-line statement count when its
    first line ran: the tracer reports the line a statement starts on."""
    import ast
    starts = {}
    try:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.stmt) and getattr(node, "end_lineno", None):
                for n in range(node.lineno, node.end_lineno + 1):
                    # the innermost statement wins (walk visits parents first)
                    starts[n] = node.lineno
    except SyntaxError:
        return set(lines)
    return {starts.get(n, n) for n in lines}


def unjudged(proposed: str, changed: List[int], ran: Set[int]) -> List[int]:
    """Changed lines no earlier test ran."""
    first = {n: next(iter(_statement_lines(proposed, [n]))) for n in changed}
    return [n for n in changed if n not in ran and first[n] not in ran]


def spans(lines: List[int]) -> str:
    """'12-14, 30' for [12, 13, 14, 30]."""
    out, run = [], []
    for n in sorted(lines):
        if run and n != run[-1] + 1:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
            run = []
        run.append(n)
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ", ".join(out)


# ── the pytest plugin (inside the test container) ──────────────────────

_hits: Set[int] = set()
_current = {"nodeid": ""}


def _counting() -> bool:
    exclude = os.environ.get("GAIA_TRACE_EXCLUDE", "")
    return not (exclude and _current["nodeid"].split("::", 1)[0].endswith(exclude))


def _make_tracer(suffix: str):
    def local(frame, event, arg):
        if event == "line" and _counting():
            _hits.add(frame.f_lineno)
        return local

    def tracer(frame, event, arg):
        if event == "call" and frame.f_code.co_filename.endswith(suffix):
            if _counting():
                _hits.add(frame.f_lineno)
            return local
        return None
    return tracer


_tracer = {"fn": None}


def _arm() -> None:
    t = _tracer["fn"]
    if t is not None and sys.gettrace() is not t:
        sys.settrace(t)
        threading.settrace(t)


def pytest_configure(config):
    suffix = os.environ.get("GAIA_TRACE_FILE", "")
    if not valid_suffix(suffix):
        return
    _tracer["fn"] = _make_tracer(suffix)
    _arm()


def pytest_runtest_protocol(item, nextitem):
    # A test that sets or clears sys.settrace itself switched the tracer off
    # for every test after it (seen on the model pool's tests): re-arm.
    _current["nodeid"] = item.nodeid
    _arm()
    return None


def pytest_unconfigure(config):
    if not os.environ.get("GAIA_TRACE_FILE"):
        return
    _tracer["fn"] = None
    sys.settrace(None)
    threading.settrace(None)
    os.write(1, f"\n{MARKER} {','.join(str(n) for n in sorted(_hits))}\n".encode())
