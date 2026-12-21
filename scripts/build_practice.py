#!/usr/bin/env python3
"""Build practice (nr5h): can she write code that isn't there yet?

The repair practice (self_repair_practice.py) asks her to fix a known bug.
This one asks her to build, in levels:

  1  one function from a short spec
  2  a small module from a spec
  3  a new feature in code that already works, without breaking it

Each task has visible tests, which she is shown and told the result of, and
hidden tests, which check the rest of the same spec. A task counts as built
only when both pass. When the visible tests pass and the hidden ones don't,
the task ends there as "hidden tests fail": she is never told about a hidden
test, so a later round can't be fitted to one.

The tasks stay out of the repo: they hold hidden tests and a reference
solution. The solution only proves the tests can be passed (`check`). It is
never shown to her and must never become training data: what she learns from
is her own answers that passed.

  # every task: the solution passes, the starting code doesn't
  docker run --rm --network none -v $PWD:/repo:ro -v DIR:/work \\
    --entrypoint python localhost:5000/gaia-core:local \\
    /repo/scripts/build_practice.py check --work /work
  # her turn (needs Prime loaded)
  docker run --rm --network gaia-network -v $PWD:/repo:ro -v DIR:/work \\
    --entrypoint python localhost:5000/gaia-core:local \\
    /repo/scripts/build_practice.py run --work /work --think --rounds 3

For a training run, `draw` picks its exam and its practice from the pool at
random and records them. Weights are never examined on a task they were
trained on, nor one the weights they came from were (a high score there could
be memory). The same exam is run before and after the training:

  build_practice.py draw --work DIR --weights v1 [--start untrained]
  build_practice.py run --work DIR --draw v1 --part exam --think

With PRACTICE_TOOLS=1 a level 3 answer first gives its SCOPE (what changes,
what is new) and picks its TOOL: functions (whole functions put in by name),
patch (SEARCH/REPLACE) or file (codemind_edit). The results file is marked
"-tools".

`near --work DIR RESULTS...` shows how close a run's saved answers came: the
share of each task's tests they pass.

A task file, DIR/tasks/level<N>/<id>.task, is sections, each opened by a line
"=== <name>": title, file, spec, visible, hidden, solution, and for level 3
start (the code as it is) and keep (tests of what it already does, which pass
before and must still pass after; she is shown them).
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import os
import random
import re
import resource
import subprocess
import symtable
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent.parent / "candidates" / "gaia-common")]

TEST_TIMEOUT = 30
MEMORY_LIMIT = 1024 ** 3
SECTIONS = ("title", "file", "spec", "visible", "hidden", "solution", "start", "keep", "context", "library")
CLOSE_FILE = "That's my thinking time. Now the whole file, in one python code block:"
CLOSE_PATCH = "That's my thinking time. Now the patch, as SEARCH/REPLACE blocks only:"


def tools_on() -> bool:
    """Level 3 answers pick their own tool (codemind_edit)."""
    return os.environ.get("PRACTICE_TOOLS", "") == "1"

# Her code runs in the tests. It has no business on the network: from inside
# the container it could reach the engine that is answering her.
_NO_NETWORK = '''
import socket
def _blocked(*a, **k):
    raise OSError("no network in build practice")
socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
'''


# ── tasks ─────────────────────────────────────────────────────────────────
def last_call(prefix: str = "") -> dict:
    """The thought and seconds of the call just made, to keep with its answer."""
    import self_repair_practice as practice
    return {prefix + k: v for k, v in practice.LAST_CALL.items()}


def parse_task(text: str, task_id: str = "", level: int = 0) -> dict:
    task: dict = {"id": task_id, "level": level}
    name, path, lines = "", None, []
    for line in [*text.splitlines(), "=== "]:
        m = re.match(r"^=== ?(\w*)(?: +(\S+))?\s*$", line)
        if not m:
            lines.append(line)
            continue
        if name in ("context", "library"):
            task.setdefault(name, {})[path] = "\n".join(lines).strip("\n") + "\n"
        elif name:
            task[name] = "\n".join(lines).strip("\n") + "\n"
        name, path, lines = m.group(1), m.group(2), []
        if name in ("context", "library") and not path:
            raise ValueError(f"{task_id}: a {name} section names its file: === {name} gaia/config.py")
        if name and name not in SECTIONS:
            raise ValueError(f"{task_id}: unknown section {name!r}")
    for key in ("title", "file"):
        task[key] = task.get(key, "").strip()
    missing = [k for k in ("title", "file", "spec", "visible", "hidden", "solution") if not task.get(k)]
    if ("start" in task) != ("keep" in task):
        missing.append("start and keep go together")
    if missing:
        raise ValueError(f"{task_id}: missing {', '.join(missing)}")
    return task


def load_tasks(work: Path, levels: list | None = None, only: list | None = None) -> list:
    tasks = []
    for path in sorted((work / "tasks").glob("level*/*.task")):
        level = int(path.parent.name.removeprefix("level"))
        if (levels and level not in levels) or (only and path.stem not in only):
            continue
        tasks.append(parse_task(path.read_text(encoding="utf-8"), path.stem, level))
    return tasks


# ── running tests ─────────────────────────────────────────────────────────
def write_tree(root: Path, task: dict, code: str) -> None:
    """Her file and the task's read-only GAIA files (level 4), with an empty
    __init__.py in every package folder that doesn't have one."""
    files = {**task.get("context", {}), task["file"]: code}
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for rel in files:
        for folder in Path(rel).parents:
            if str(folder) != "." and not (root / folder / "__init__.py").exists():
                (root / folder / "__init__.py").write_text("", encoding="utf-8")

def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (TEST_TIMEOUT, TEST_TIMEOUT))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 ** 2, 10 * 1024 ** 2))


def run_tests(task: dict, code: str, which: tuple) -> tuple:
    """(passed, output) for the named test sections with `code` as the file."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tree(root, task, code)
        (root / "conftest.py").write_text(_NO_NETWORK, encoding="utf-8")
        files = []
        for name in which:
            if task.get(name):
                files.append(f"test_{name}.py")
                (root / files[-1]).write_text(task[name], encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": tmp, "HOME": tmp, "TMPDIR": tmp,
               "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short",
                                *files], cwd=tmp, env=env, capture_output=True, text=True,
                               timeout=TEST_TIMEOUT, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return False, "E   the tests ran out of time (is there a loop that doesn't end?)"
        return r.returncode == 0, (r.stdout + r.stderr).replace(tmp + "/", "")[-8000:]


# ── what her code did (2026-12-20) ────────────────────────────────────────
# 49 of 77 failed baseline answers failed tests she could see, often on a rule
# she had stated right (a slip, a branch that never runs). A fact about her
# code, not a rule for her: the first failing test she can see is run again
# under a tracer, and her retry shows the lines of her file it ran with the
# values they set. Never for hidden tests.
_TRACER = r'''
import importlib, inspect, linecache, reprlib, sys, tempfile
from pathlib import Path
FILE, MOD, TEST, HEAD, TAIL = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
r = reprlib.Repr(); r.maxstring = 48; r.maxother = 48; r.maxlist = r.maxtuple = r.maxset = r.maxdict = 6; r.maxlevel = 3
fn = getattr(importlib.import_module(MOD), TEST)
args = {}
for name in inspect.signature(fn).parameters:
    if name != "tmp_path":
        sys.exit(0)
    args[name] = Path(tempfile.mkdtemp())
steps, seen, count = [], {}, [0]
def note(text):
    count[0] += 1
    steps.append(text)
    if len(steps) > HEAD + TAIL:
        del steps[HEAD]
def tracer(frame, event, arg):
    if not frame.f_code.co_filename.endswith("/" + FILE):
        return None
    key = id(frame)
    if event in ("line", "return"):
        now = {k: v for k, v in frame.f_locals.items() if not k.startswith("__")}
        old = seen.get(key)
        changed = [k for k in now if old is None or k not in old or old[k] is not now[k]] if old is not None else []
        for k in changed:
            try:
                note(f"        {k} = {r.repr(now[k])}")
            except Exception:
                note(f"        {k} = <can't be shown>")
        seen[key] = dict(now)
    if event == "call":
        seen[key] = {k: v for k, v in frame.f_locals.items() if not k.startswith("__")}
        note(f"  -> {frame.f_code.co_name}(" + ", ".join(f"{k}={r.repr(v)}" for k, v in seen[key].items()) + ")")
    elif event == "line":
        text = linecache.getline(frame.f_code.co_filename, frame.f_lineno).rstrip()
        if not (text.rstrip().endswith(",") or text.strip()[:1] in ")]}"):    # inside a call or a literal
            note(f"  {frame.f_lineno:4d}| {text}")
    elif event == "return":
        note(f"  <- {frame.f_code.co_name} returns {r.repr(arg)}")
        seen.pop(key, None)
    elif event == "exception":
        note(f"  !! {arg[0].__name__}: {r.repr(str(arg[1]))}")
    return tracer
sys.settrace(tracer)
try:
    fn(**args)
except BaseException:
    pass
finally:
    sys.settrace(None)
cut = count[0] - len(steps)
if cut > 0:
    steps.insert(HEAD, f"  ... {cut} steps left out ...")
print("\n".join(steps))
'''


def trace_on() -> bool:
    return os.environ.get("PRACTICE_TRACE") == "1"


def trace(task: dict, code: str, section: str, out: str) -> str:
    """What her code did in the first failing `section` test ("visible" or
    "keep" only), as text for her next try; "" when it can't be shown."""
    if section not in ("visible", "keep"):
        return ""
    m = re.search(rf"^(?:FAILED|ERROR) test_{section}\.py::(test_\w+)", out or "", re.M)
    if not m:
        return ""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tree(root, task, code)
        (root / f"test_{section}.py").write_text(task[section], encoding="utf-8")
        (root / "conftest.py").write_text(_NO_NETWORK, encoding="utf-8")
        (root / "trace_run.py").write_text("import conftest\n" + _TRACER, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": tmp, "HOME": tmp, "TMPDIR": tmp,
               "PYTHONDONTWRITEBYTECODE": "1", "TZ": "UTC", "LANG": "C.UTF-8"}
        try:
            r = subprocess.run([sys.executable, "trace_run.py", task["file"], f"test_{section}", m.group(1),
                                "25", "70"], cwd=tmp, env=env, capture_output=True, text=True,
                               timeout=TEST_TIMEOUT, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return ""
        steps = r.stdout.strip()
    if not steps:
        return ""
    return (f"\n\nWhat your code did in {m.group(1)} (the lines of {task['file']} it ran, with the values "
            f"they set):\n{steps[-4000:]}")


def failure(out: str) -> str:
    """What went wrong, in pytest's own words."""
    keep = [ln for ln in out.splitlines()
            if (ln.startswith(("E ", "FAILED", "ERROR", "    ")) or re.match(r"^\S+\.py:\d+:", ln))
            and "site-packages" not in ln and "Warning" not in ln]   # pytest's own warnings aren't hers
    return "\n".join(keep[-30:])[-2500:] or out[-800:]


# ── her turn ──────────────────────────────────────────────────────────────
def _allowed(task: dict) -> str:
    """What her code may use, for the rules."""
    if task.get("context"):
        return "standard library and the GAIA code files listed" if lookup_on() and not docs_only() else \
            "standard library and the GAIA files shown"
    return "standard library only"


def _libs(task: dict) -> str:
    return f"- {_allowed(task)[0].upper()}{_allowed(task)[1:]}\n\n"


# ── her library (nr5h.1, 2026-12-20) ──────────────────────────────────────
# Azrael: she should reason from her documents first (founding documents,
# blueprints, whatever describes the code and how it connects), read with her
# CFR tools. Pasting the files into the prompt hands them to her: checking is
# then never her choice, and the habit can't form or be seen. With
# PRACTICE_LOOKUP=1 a level 4 prompt lists the library (codemind_library) and
# she reads by answering cfr_status / cfr_focus lines. Reading doesn't use up
# a try; what she read stays with the task.
LOOKUP_CALLS = 2                 # reading answers per try


def lookup_on() -> bool:
    """PRACTICE_LOOKUP=1: her library is listed, code files too, and nothing
    pasted. =docs: the code files are pasted as before and only the documents
    (blueprints, founding documents) are listed to read (2026-12-21: with
    nothing pasted she read on 6 of 30 tasks and built 1)."""
    return os.environ.get("PRACTICE_LOOKUP") in ("1", "docs", "named")


def docs_only() -> bool:
    """Code pasted, documents apart: =docs and =named."""
    return os.environ.get("PRACTICE_LOOKUP") in ("docs", "named")


# PRACTICE_LOOKUP=named (2026-12-21, Azrael: fetch them for her, and keep
# working on the habit): with the documents only listed she read none in 30
# tries, though her thinking named the file the spec pointed at ("the exact
# rules aren't provided here") and guessed. So the documents the spec names are
# pasted with the code, the way CodeMind would fetch them; the rest stay listed.
def named_on() -> bool:
    return os.environ.get("PRACTICE_LOOKUP") == "named"


def unread_on() -> bool:
    """PRACTICE_UNREAD=1: the habit side. The list says which documents the
    spec names and that their text isn't in the prompt, and a retry says which
    of them she hasn't read on this task. Facts about the prompt and her try."""
    return os.environ.get("PRACTICE_UNREAD") == "1"


def named_docs(task: dict) -> list:
    """The library documents the spec names, by path or by file name (from
    the spec as written, before the prompt adds documents to it)."""
    if "named" in task:
        return task["named"]
    spec = task.get("spec", "")
    return [p for p in sorted(task.get("library", {})) if p in spec or re.search(
        r"(?<![\w/.-])" + re.escape(p.rsplit("/", 1)[-1]) + r"(?![\w-])", spec)]


def task_library(task: dict):
    from gaia_common.utils.codemind_library import Library
    return Library({**({} if docs_only() else task.get("context", {})), **task.get("library", {})})


def reading(task: dict, read: list, left: int) -> str:
    """What she has read on this task, for every prompt after it."""
    lib = task_library(task)
    return ("\n\n--- What you read ---\n" + "\n".join(lib.read(*r) for r in read)
            + ("" if left else "\n(No more reading on this try: answer the task.)"))


def _or_read(task: dict) -> str:
    """With her library on, reading is one of the answers the format allows:
    the screen of 2026-12-20 had her skip it because the last line allowed
    only code ("the instructions say to respond with only the code block")."""
    listed = not named_on() or set(task.get("library", {})) - set(named_docs(task))
    return " Or, to read first: only CFR lines." if task.get("context") and lookup_on() and listed else ""


def build_prompt(task: dict) -> str:
    """The task as she sees it: the spec, the code when there is some, the
    visible tests, and how to answer."""
    from gaia_common.utils.codemind_engine import CodeMindEngine
    if task.get("context") and lookup_on() and not docs_only():     # level 4, her library: listed, read on request
        task = {**task, "spec": task["spec"] + "\n" + task_library(task).catalog(
            "none are shown here; the tests use the code files as they are")}
    elif task.get("context"):     # level 4: the GAIA files her code connects to
        task = {**task, "spec": task["spec"] + "\nGAIA files your code uses (read only; the tests use them as "
                "they are):\n\n" + "\n".join(f"{rel}:\n```python\n{text}```" if rel.endswith(".py") else
                                               f"{rel}:\n```\n{text}```" for rel, text in task["context"].items())}
        named = named_docs(task)
        task = {**task, "named": named}
        if named_on() and named:     # =named: the documents the spec names, fetched for her
            task = {**task, "spec": task["spec"] + "\nGAIA documents the spec names:\n\n" + "\n".join(
                f"{p}:\n```\n{task['library'][p]}```" for p in named)}
        rest = {p: t for p, t in task.get("library", {}).items() if not (named_on() and p in named)}
        if lookup_on() and rest:     # =docs (=named: the others) are listed besides
            from gaia_common.utils.codemind_library import Library
            marks = {p: "the spec names it; its text isn't in this prompt" for p in named if p in rest} \
                if unread_on() else None
            task = {**task, "spec": task["spec"] + "\n" + Library(rest).catalog("not shown here", marks)}
    if task.get("start"):
        ask = (f"New feature: {task['title']}\n\n{task['spec']}\n"
               "What the code does today must keep working. These tests pass now and must still pass:\n"
               f"```python\n{task['keep']}```\n\n"
               f"These tests are for the new feature:\n```python\n{task['visible']}```")
        # The answer format her real loop uses, so what she learns here carries over.
        patch = CodeMindEngine.build_fix_prompt(file_path=task["file"], issue_description="@@", patch_mode=True,
                                                file_content="@@")
        rules = patch[patch.index("- Respond with one or more"):patch.index("- Do NOT rewrite")]
        if tools_on():
            from gaia_common.utils import codemind_edit
            view, folded = codemind_edit.code_view(task["start"])
            return (f"You are CodeMind, GAIA's code self-improvement layer. Add the feature below to {task['file']}.\n\n"
                    f"{ask}\n\nCURRENT CODE ({task['file']}):\n```python\n{view}```\n\nRULES:\n"
                    "- The tests show part of the spec; the code must do all of it\n"
                    f"{_libs(task)}"
                    f"{codemind_edit.rules(folded)}"
                    + ("- After the edit you may write a line NOTES: and, below it, what you worked out that "
                       "your next try should know\n" if notes_on() else "")
                    + "\nRespond with ONLY the SCOPE and TOOL lines and the edit"
                    + (", then your NOTES" if notes_on() else "") + f". No explanation.{_or_read(task)}")
        return (f"You are CodeMind, GAIA's code self-improvement layer. Add the feature below to {task['file']}.\n\n"
                f"{ask}\n\nCURRENT CODE ({task['file']}):\n```python\n{task['start']}```\n\nRULES:\n"
                "- The tests show part of the spec; the code must do all of it\n"
                f"{rules}"
                f"{_libs(task)}"
                "Respond with ONLY the SEARCH/REPLACE block(s). No markdown fences around them. No explanation."
                f"{_or_read(task)}")
    return (f"You are CodeMind, GAIA's code self-improvement layer. Write {task['file']}.\n\n"
            f"{task['title']}\n\n{task['spec']}\n"
            f"These tests will import it:\n```python\n{task['visible']}```\n\nRULES:\n"
            "- The tests show part of the spec; the code must do all of it\n"
            f"- Python 3.11, {_allowed(task)}\n\n"
            f"Respond with ONLY the complete {task['file']}, in one ```python code block. No explanation."
            f"{_or_read(task)}")


_FENCE = re.compile(r"^```[a-zA-Z]*[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


def read_file_answer(answer: str) -> tuple:
    """(code, why not). The longest code block; an answer with no block is
    taken whole when it is Python."""
    blocks = _FENCE.findall(answer or "")
    if not blocks and "```" in (answer or ""):   # opened and never closed
        blocks = [re.sub(r"^.*?```[a-zA-Z]*[ \t]*\n", "", answer, count=1, flags=re.S)]
    code = max(blocks, key=len) if blocks else (answer or "")
    if not code.strip():
        return None, "there was no code in the answer"
    try:
        ast.parse(code)
    except (SyntaxError, ValueError) as e:
        return None, f"it isn't valid Python: {e}"
    return code.rstrip("\n") + "\n", ""


def read_patch_answer(answer: str, start: str) -> tuple:
    from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks
    blocks, why = parse_patch_blocks(answer or "")
    if why:
        return None, why
    code, why = apply_patch(start, blocks, fuzzy=True)
    return (code, "") if code is not None else (None, why)


def read_tools_answer(answer: str, start: str) -> tuple:
    from gaia_common.utils.codemind_edit import read_answer
    edit = read_answer(answer, start)
    return edit.code, edit.why, edit


def read_answer_for(task: dict, answer: str) -> tuple:
    """(code, why not). Her notes, when she writes them, aren't code."""
    if notes_on():
        answer = her_notes(answer)[0]
    if not task.get("start"):
        return read_file_answer(answer)
    if tools_on():
        return read_tools_answer(answer, task["start"])[:2]
    return read_patch_answer(answer, task["start"])


# ── her notes (dw0q step 1, 2026-12-18) ───────────────────────────────────
# Working notes she writes after her edit and reads on her next try: what she
# worked out, in her own words. On by default since 2026-12-19 (995m.7: best of
# three arms against the baseline and the carried thought; PRACTICE_NOTES=0 off).
# Code is never taken for notes: only a NOTES: line after her last code starts them.
CLOSE_NOTES = "That's my thinking time. Now my answer: SCOPE, TOOL, the edit, then my NOTES:"
_NOTES = re.compile(r"^[ \t]*NOTES:[ \t]*", re.M)


def notes_on() -> bool:
    return os.environ.get("PRACTICE_NOTES", "1") == "1"


def her_notes(answer: str) -> tuple:
    """(the answer without its notes, her notes or "")."""
    fence = max(answer.rfind("```"), answer.rfind(">>>>>>> REPLACE"))   # the end of her last code
    for m in _NOTES.finditer(answer):
        if m.start() > fence:
            return answer[:m.start()].rstrip(), answer[m.end():].strip()
    return answer, ""


def attempt_code(task: dict, answer: str) -> str | None:
    return read_answer_for(task, answer)[0]


def attempt(task: dict, answer: str) -> tuple:
    """(outcome, why, code). Outcomes: built, no usable code, breaks what
    worked, visible tests fail, hidden tests fail."""
    code, why = read_answer_for(task, answer)
    if code is None:
        return "no usable code", why, None
    return judge(task, code) + (code,)


# ── names her code never defines (2026-12-20) ──────────────────────────────
# In the level 4 baseline 4 of 23 unbuilt tasks used a name from a GAIA file
# she was shown (get_config, SkipTask, ...) without importing it; one showed
# only in a hidden test, which ends the task unseen. Which names her code uses
# without defining or importing them is a fact about her code, found without
# running any test, so she is told it whether or not the tests she sees pass.
NAMES_UNDEFINED = "uses undefined names"
_MODULE_NAMES = set(dir(builtins)) | {"__file__", "__builtins__", "__path__"}


def names_on() -> bool:
    return os.environ.get("PRACTICE_NAMES") == "1"


def undefined_names(code: str) -> list:
    """[(name, first line)] of the names the code reads as module globals but
    never binds there (by assignment, def, class, import, or `global` in a
    function) and that aren't builtins. [] when it can't be parsed or has a
    star import (then nothing can be said)."""
    try:
        tree, top = ast.parse(code), symtable.symtable(code, "her.py", "exec")
    except (SyntaxError, ValueError):
        return []
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return []
    bound = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    read: dict = {}                                  # name -> the lines of the scopes that read it as a global

    def walk(table) -> None:
        for s in table.get_symbols():
            if table is top:
                if s.is_referenced():
                    read.setdefault(s.get_name(), set()).add(0)
            # is_global() alone misreads every local of a function named "top" (Python
            # 3.11's symtable takes that name for the module), so a local or a
            # parameter never counts
            elif s.is_declared_global() or (s.is_global() and not s.is_local() and not s.is_parameter()):
                if s.is_declared_global() and s.is_assigned():
                    bound.add(s.get_name())
                if s.is_referenced():
                    read.setdefault(s.get_name(), set()).add(table.get_lineno())
        for child in table.get_children():
            walk(child)
    walk(top)
    missing = set(read) - bound - _MODULE_NAMES
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
              ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def uses(node, name, skip_scopes: bool) -> list:
        out, todo = [], list(ast.iter_child_nodes(node))
        while todo:
            n = todo.pop()
            if isinstance(n, ast.Name) and n.id == name:
                out.append(n.lineno)
            if not (skip_scopes and isinstance(n, scopes)):
                todo.extend(ast.iter_child_nodes(n))
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # its decorators, defaults, annotations and bases run in the scope around it
                todo.extend(n.decorator_list)
                todo.extend(getattr(n, "bases", []) + [k.value for k in getattr(n, "keywords", [])])
                if not isinstance(n, ast.ClassDef):
                    a = n.args
                    todo.extend(a.defaults + [d for d in a.kw_defaults if d is not None])
                    todo.extend(x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]
                                if x is not None and x.annotation is not None)
                    if n.returns is not None:
                        todo.append(n.returns)
        return out

    found = []
    for name in missing:
        lines = []
        for at in read[name]:          # the line where it is used in a scope that doesn't define it
            if at == 0:
                lines += uses(tree, name, True)
            else:
                for n in ast.walk(tree):
                    if isinstance(n, scopes) and n.lineno == at:
                        lines += uses(n, name, False)
        found.append((name, min(lines) if lines else 0))
    return sorted(found, key=lambda x: (x[1], x[0]))


def names_fact(code: str) -> str:
    """The sentence she is shown, or "" when every name is defined."""
    names = undefined_names(code)
    if not names:
        return ""
    return ("Your code uses names it never defines or imports: "
            + ", ".join(f"{n} (line {line})" for n, line in names) + ".")


def judge(task: dict, code: str) -> tuple:
    """(outcome, why) for a whole file."""
    names = "\n\n" + names_fact(code) if names_on() and names_fact(code) else ""
    if task.get("keep"):
        ok, out = run_tests(task, code, ("keep",))
        if not ok:
            return "breaks what worked", (failure(out) + changed(task, code, out, "keep", True)
                                          + (trace(task, code, "keep", out) if trace_on() else "") + names)
    ok, out = run_tests(task, code, ("visible",))
    if not ok:
        return "visible tests fail", (failure(out) + changed(task, code, out, "visible", False)
                                      + (trace(task, code, "visible", out) if trace_on() else "") + names)
    if names:       # decided by her code alone, before any hidden test runs
        return NAMES_UNDEFINED, names.strip()
    ok, out = run_tests(task, code, ("hidden",))
    return ("built", "") if ok else ("hidden tests fail", failure(out))


# ── her own tests (2026-12-16) ────────────────────────────────────────────
# Each hidden test she failed in the a6144-tools runs checked a sentence the
# spec states outright that the given tests don't check. So when her code
# passes the given tests, she writes tests for the rest of the spec; they
# run on her code, and what fails comes back to her once. Her tests are hers;
# the hidden tests stay unseen, and whether she is asked never depends on
# them.
SELF_TEST_CLOSE = "That's my thinking time. Now my tests, as one Python module:"
VISIBLE_PASSED = ("built", "hidden tests fail")     # both mean: keep and visible pass


def self_tests_on() -> bool:
    return os.environ.get("PRACTICE_SELF_TESTS") == "1"


def self_tests_blind() -> bool:
    """Her tests written from the spec alone, without her code (2026-12-19:
    seeing it, 36% of her tests repeated her code's misreading of the spec)."""
    return os.environ.get("PRACTICE_SELF_TESTS_BLIND") == "1"


def self_test_prompt(task: dict, code: str) -> str:
    module = task["file"].removesuffix(".py").replace("/", ".")
    shown = "" if self_tests_blind() else f"YOUR CODE ({task['file']}):\n```python\n{code}```\n\n"
    return (f"You are CodeMind, GAIA's code self-improvement layer. Your code for the feature below passes "
            f"the tests you were given. The spec says more than they check.\n\n"
            f"Feature: {task['title']}\n\n{task['spec']}\n\n{shown}"
            f"The tests you were given:\n```python\n{task['visible']}```\n\n"
            "Write pytest tests for what the spec says that these tests don't check: a test for each such "
            f"sentence of the spec, named for what it checks. Import from {module} as the tests above do. "
            "Test what the spec says, not what your code happens to do. "
            "Respond with ONLY one ```python block.")


def given_setup(tests: str) -> str:
    """The imports and helpers of the given tests, without their tests: her
    tests used the given tests' Clock without it (44cn part 5)."""
    try:
        tree = ast.parse(tests or "")
    except SyntaxError:
        return ""
    keep = [n for n in tree.body if not (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                                          and n.name.startswith("test"))]
    return "\n".join(ast.get_source_segment(tests, n) or "" for n in keep)


_BLOCK = re.compile(r"^_{3,} (test_\w+) _{3,}$", re.M)


def sort_failures(out: str, file: str) -> tuple:
    """(failures that reach her code, [(test, error) for tests that don't run]).
    A test fails on the code when an assertion fails, an expected error
    isn't raised, or the traceback goes through her file; one that stops
    on a name it never defined says nothing about the code."""
    parts = _BLOCK.split(out or "")
    real, broken = [], []
    for name, body in zip(parts[1::2], parts[2::2]):
        body = body.split("\n= ")[0].split("\n=====")[0]
        errors = [ln for ln in body.splitlines() if ln.startswith("E ")]
        reaches = (f"{file}:" in body or any("assert" in ln or "DID NOT RAISE" in ln or "AssertionError" in ln
                                              for ln in errors))
        if reaches:
            real.append(f"{name}:\n" + "\n".join(ln for ln in body.strip().splitlines()[-12:]))
        else:
            broken.append((name, (errors[-1][1:].strip() if errors else "it doesn't run")[:160]))
    return "\n\n".join(real)[-2500:], broken


def _passing(tests: str, task: dict, code: str) -> list:
    """The names of her tests that pass on this code."""
    out = run_tests({**task, "mine": tests}, code, ("mine",))[1]
    ran = set(re.findall(r"^def (test_\w+)", tests, re.M))
    bad = set(re.findall(r"^(?:FAILED|ERROR) \S*?::(\w+)", out, re.M)) | set(_BLOCK.findall(out))
    if not re.search(r"\d+ (passed|failed)", out):      # nothing ran
        return []
    return sorted(ran - bad)


def fix_prompt(task: dict, code: str, report: str) -> str:
    """The feature prompt with her code as the code, and her own failing tests.
    A task that writes a whole file (levels 1-2) asks for the whole file again."""
    if not task.get("start"):
        return (build_prompt(task) + f"\n\nYOUR CODE ({task['file']}):\n```python\n{code}```\n\n"
                "It passes the given tests. You wrote tests for the rest of the spec, and on this code these "
                "fail:\n" + report
                + "\n\nWhere the code misses the spec, fix the code. Where one of your tests is wrong about the "
                f"spec, leave the code as it is for that. Write the complete {task['file']} again, in one "
                "```python code block.")
    return (build_prompt({**task, "start": code})
            + "\n\nThe code above is yours: it passes the given tests. You wrote tests for the rest of the "
            "spec, and on this code these fail:\n" + report
            + "\n\nWhere the code misses the spec, fix the code. Where one of your tests is wrong about the "
            "spec, leave the code as it is for that. Answer with SCOPE, TOOL and the edit.")


def self_check(task: dict, code: str, ask, temperature: float) -> tuple:
    """(code to score, record). One round: her tests, then a fix if they fail."""
    import self_repair_practice as practice
    record: dict = {}
    close = practice.close_line()
    practice.set_close_line(SELF_TEST_CLOSE)
    try:
        prompt = self_test_prompt(task, code)
        answer = ask(prompt, temperature)
    finally:
        practice.set_close_line(close)
    tests, why = read_file_answer(answer)
    record.update(prompt=prompt, answer=answer, **last_call())
    if tests is None:
        record["outcome"] = f"no tests: {why}"
        return code, record
    tests = given_setup(task.get("visible") or "") + "\n\n\n" + tests
    ok, out = run_tests({**task, "mine": tests}, code, ("mine",))
    said = re.findall(r"(\d+) (passed|failed|error)", out)
    record["counts"] = {k: int(n) for n, k in said}
    if ok:
        record["outcome"] = "her tests pass"
        return code, record
    real, broken = sort_failures(out, task["file"])
    record["broken"] = [b[0] for b in broken]
    if not real:
        record["outcome"] = "her tests don't reach the code"
        return code, record
    report = real + ("\n\nThese of your tests didn't run, so they say nothing about the code: "
                     + "; ".join(f"{n} ({e})" for n, e in broken) if broken else "")
    prompt = fix_prompt(task, code, report)
    answer = ask(prompt, temperature)
    if task.get("start"):
        from gaia_common.utils.codemind_edit import read_answer
        edit = read_answer(answer, code)
        fixed, unusable = edit.code, edit.why
    else:
        fixed, unusable = read_file_answer(answer)
    record.update(fix_prompt=prompt, fix_answer=answer, **last_call("fix_"))
    if fixed is None:
        record["outcome"] = f"fix unusable ({(unusable or '')[:120]})"
        return code, record
    if fixed == code:
        record["outcome"] = "she left the code as it was"
        return code, record
    # Her tests can be wrong (44cn part 5: 2 of 3 tasks). A fix is kept only
    # when it makes one of her failing tests pass and breaks none that passed:
    # a change that doesn't move her own tests isn't a fix for them.
    passed_before = set(_passing(tests, task, code))
    passed_after = set(_passing(tests, task, fixed))
    record["her_tests_fixed"] = sorted(passed_after - passed_before)
    if not passed_after - passed_before or passed_before - passed_after:
        record["outcome"] = ("fix not kept: it fixes none of her failing tests" if not passed_after - passed_before
                             else "fix not kept: it breaks her tests that passed")
        return code, record
    outcome, _ = judge(task, fixed)
    if outcome not in VISIBLE_PASSED:           # her fix broke what the given tests check: not kept
        record["outcome"] = f"fix not kept ({outcome})"
        return code, record
    ok2, _ = run_tests({**task, "mine": tests}, fixed, ("mine",))
    record["outcome"] = "fixed; her tests pass" if ok2 else "fixed; some of her tests still fail"
    return fixed, record


def changed(task: dict, code: str, out: str, tests: str, original_passed: bool) -> str:
    """What the failing tests run that her code changed, as diffs: a fact
    about her answer for the next try (a6144-tools run, 2026-12-15: given
    only the failing test, she sent the same code back in 5 of 8 tasks)."""
    if not task.get("start") or os.environ.get("PRACTICE_SHOW_CHANGED", "1") == "0":
        return ""
    from gaia_common.utils.codemind_edit import changed_under_test
    text = changed_under_test(task["start"], code, out, task.get(tests) or "", original_passed)
    return "\n\n" + text if text else ""


def carry_thought_on() -> bool:
    """Show her the end of her own last thought on a retry (Azrael,
    2026-12-17: keep a thought in her mind past one call). Off by default."""
    return os.environ.get("PRACTICE_CARRY_THOUGHT", "0") == "1"


def carried(thought: str) -> str:
    """The end of her last thought, where she was working out the details
    (the start mostly restates the task), at most PRACTICE_THOUGHT_CHARS."""
    keep = int(os.environ.get("PRACTICE_THOUGHT_CHARS", "8000"))
    thought = (thought or "").strip()
    if len(thought) <= keep:
        return thought
    cut = thought[-keep:]
    cut = cut[cut.find("\n") + 1:] if "\n" in cut[:400] else cut
    return "(the first part is left out)\n" + cut


def retry_prompt(prompt: str, task: dict, history: list, same_as: int = 0, thought: str = "",
                 read: list | None = None) -> str:
    """The next try: the task as before, her last answer and what happened;
    with carry_thought_on(), also the end of her thinking on it."""
    answer, outcome, why = history[-1]
    answer, notes = her_notes(answer) if notes_on() else (answer, "")
    said = {"no usable code": "It couldn't be used",
            "breaks what worked": "It breaks something the code did before",
            "visible tests fail": "It runs, but the tests fail",
            NAMES_UNDEFINED: "It passes the tests you were given, but"}[outcome]
    again = ("The code above is unchanged: your last try was not kept. Answer again, corrected: SCOPE, TOOL "
             "and the whole edit." if task.get("start") and tools_on() else
             "The code above is unchanged: your last patch was not kept. Write the whole patch again, corrected. "
             "Reply with SEARCH/REPLACE blocks only." if task.get("start") else
             f"Write the complete {task['file']} again, corrected, in one ```python code block.")
    again += _or_read(task)
    unread = [p for p in named_docs(task) if not (named_on() or any(r[1] == p for r in read or []))]
    if unread_on() and lookup_on() and unread:
        again = (f"The spec names {', '.join(unread)}; you haven't read "
                 f"{'it' if len(unread) == 1 else 'them'} on this task. ") + again
    shown = int(os.environ.get("PRACTICE_SHOWN_CHARS", "6000"))
    mind = (f"\n\n--- Your thinking on your last try (its end) ---\n{carried(thought)}"
            if thought and carry_thought_on() else "")
    if notes:
        mind += f"\n\n--- Your notes from your last try ---\n{notes[:shown]}"
    return (f"{prompt}{mind}\n\n--- Your last try ---\n{answer.strip()[:shown]}\n--- Result ---\n"
            + (f"It does the same as your try {same_as}, so it fails the same way.\n" if same_as else "")
            + f"{said}:\n{why}\n\nThe tests are correct. {again}")


def failing(why: str) -> int:
    """How many tests a failure report names as failing."""
    return len(re.findall(r"^(?:FAILED|ERROR) ", why or "", re.M))


def progressed(before: tuple, now: tuple) -> bool:
    """Whether a try got further than the one before: a better outcome, or
    the same one with fewer of the given tests failing. (outcome, why)."""
    if _RANK[now[0]] != _RANK[before[0]]:
        return _RANK[now[0]] > _RANK[before[0]]
    return now[0] in ("breaks what worked", "visible tests fail") and 0 < failing(now[1]) < failing(before[1])


def run_task(task: dict, ask, rounds: int, temps: list, extra: int = 0) -> dict:
    """Her tries at one task. `ask(prompt, temperature)` returns her answer.
    `extra`: up to that many tries past `rounds`, each only while the last
    try got further than the one before (Azrael, 2026-12-16: some things
    take more tries, but not every run should take five)."""
    prompt = build_prompt(task)
    row = {"id": task["id"], "level": task["level"], "temps": list(temps), "rounds": [], "tries": []}
    started, history, seen, this = time.time(), [], {}, prompt
    read: list = []                  # what she has read on this task (nr5h.1)
    retry_args: tuple = (0, "")
    auto = not temps                  # [] means --temps auto
    t = AUTO_START
    rnd, allowed = 0, rounds
    while rnd < allowed:
        rnd += 1
        if not auto:
            t = temps[min(rnd, len(temps)) - 1]
        answer = ask(this, t)
        calls: list = []
        while lookup_on() and task.get("context") and len(calls) < LOOKUP_CALLS:
            want = task_library(task).requests(her_notes(answer)[0] if notes_on() else answer)
            if want is None:
                break
            calls.append({"prompt": this, "answer": answer, "asked": [list(w) for w in want], **last_call()})
            read += [w for w in want if w not in read]
            current = prompt + reading(task, read, LOOKUP_CALLS - len(calls))
            this = current if not history else retry_prompt(current, task, history, *retry_args, read=read)
            answer = ask(this, t)
        outcome, why, code = attempt(task, answer)
        # Her passing answers are what she may learn from, so each try keeps
        # the prompt it answered.
        row["tries"].append({"round": rnd, "prompt": this, "answer": answer, "outcome": outcome, "why": why,
                             "temperature": t, **last_call()})
        if calls:                 # her reading answers on this try, before the one judged
            row["tries"][-1]["lookups"] = calls
        if notes_on():
            row["tries"][-1]["her_notes"] = her_notes(answer)[1]
        if task.get("start") and tools_on():   # what she judged the change to be, and the tool she took
            edit = read_tools_answer(her_notes(answer)[0] if notes_on() else answer, task["start"])[2]
            row["tries"][-1].update(tool=edit.tool, scope=edit.scope.said, wrote=edit.wrote, notes=edit.notes)
        row["rounds"].append(outcome)
        if outcome in VISIBLE_PASSED:
            if self_tests_on() and (tools_on() or not task.get("start")):   # not on bare patches
                code, row["self_check"] = self_check(task, code, ask, t)
                outcome, why = judge(task, code)
                row["rounds"].append(outcome)
            break
        key = code if code is not None else " ".join(answer.split())
        history.append((answer, outcome, why))
        retry_args = (seen.get(key, 0), row["tries"][-1].get("thought", ""))
        this = retry_prompt(prompt + (reading(task, read, 1) if read else ""), task, history, *retry_args,
                            read=read)
        if key in seen:
            row.setdefault("repeats", []).append(rnd)
        if rnd == allowed and allowed < rounds + extra and len(history) > 1 \
                and progressed(history[-2][1:], history[-1][1:]):
            allowed += 1
            row.setdefault("extra_rounds", []).append(rnd + 1)
        if auto:
            before = row["rounds"][-2] if len(row["rounds"]) > 1 else ""
            t, row["tries"][-1]["next_temperature_why"] = next_temperature(t, before, outcome, key in seen)
        seen.setdefault(key, rnd)
    row.update(outcome=row["rounds"][-1], seconds=round(time.time() - started, 1))
    return row


def summary(rows: list) -> str:
    out = []
    for level in sorted({r["level"] for r in rows}):
        mine = [r for r in rows if r["level"] == level]
        built = [r for r in mine if r["outcome"] == "built"]
        first = sum(r["rounds"][:1] == ["built"] and r["outcome"] == "built" for r in mine)
        rest = {}
        for r in mine:
            if r["outcome"] != "built":
                rest[r["outcome"]] = rest.get(r["outcome"], 0) + 1
        tries = sorted(len(r["tries"]) for r in built)
        out.append(f"level {level}: built {len(built)} of {len(mine)} ({first} on the first try"
                   + (f"; tries to build: {', '.join(map(str, tries))}" if tries else "") + ")"
                   + ("; " + ", ".join(f"{k} {v}" for k, v in sorted(rest.items())) if rest else ""))
    return "\n".join(out)


def tests_passed(task: dict, code: str | None) -> int:
    """How many of a task's visible and hidden tests this code passes; 0 when
    it breaks what worked."""
    if code is None or (task.get("keep") and not run_tests(task, code, ("keep",))[0]):
        return 0
    n = 0
    for name in ("visible", "hidden"):   # apart: one that can't be imported doesn't hide the other
        said = re.findall(r"^(?:.*, )?(\d+) passed\b.* in ", run_tests(task, code, (name,))[1], re.M)
        n += int(said[-1]) if said else 0
    return n


def near(work: Path, files: list, quiet: bool = False) -> dict:
    """How close saved answers came: per task, the share of its tests her last
    try passes. Built or not says nothing about progress while most fail; this
    does. Costs no mind's time. A feature task also shows what the untouched
    code passes."""
    tasks, shares, firsts = {t["id"]: t for t in load_tasks(work)}, {}, {}
    for f in files:
        for row in map(json.loads, filter(None, Path(f).read_text(encoding="utf-8").splitlines())):
            task = tasks[row["id"]]
            total = tests_passed(task, task["solution"])
            got = [tests_passed(task, attempt_code(task, t["answer"])) for t in row["tries"]]
            shares.setdefault(task["level"], []).append(got[-1] / total)
            firsts.setdefault(task["level"], []).append(got[0] / total)
            if quiet:
                continue
            print(f"L{task['level']} {task['id']}: {' -> '.join(map(str, got))} of {total}"
                  + (f" (untouched: {tests_passed(task, task['start'])})" if task.get("start") else "")
                  + (" built" if row["outcome"] == "built" else ""), flush=True)
    for level, got in sorted(shares.items()):
        first = firsts[level]
        print(f"level {level}: {sum(got) / len(got):.0%} of the tests passed on average, {len(got)} tasks"
              f" (first try {sum(first) / len(first):.0%})", flush=True)
    return shares


# ── exam and practice ─────────────────────────────────────────────────────
UNTRAINED = "untrained"


def load_draws(work: Path) -> dict:
    """weights name -> the draw they are trained with."""
    path = work / "draws.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return {d["weights"]: d for d in map(json.loads, filter(None, lines))}


def practised(draws: dict, weights: str) -> set:
    """Every task these weights, or any they came from, practised."""
    seen: set = set()
    while weights != UNTRAINED:
        if weights not in draws:
            raise ValueError(f"no draw recorded for weights {weights!r}")
        seen.update(draws[weights]["practice"])
        weights = draws[weights]["start"]
    return seen


def draw(work: Path, weights: str, start: str = UNTRAINED, exam: int = 10, practice: int = 10,
         seed: int | None = None) -> dict:
    """Pick `exam` and `practice` tasks per level for training `weights` from
    `start`, at random, and record it."""
    draws = load_draws(work)
    if weights == UNTRAINED or weights in draws:
        raise ValueError(f"weights {weights!r} already have a draw")
    seen = practised(draws, start)
    seed = random.SystemRandom().randrange(10 ** 9) if seed is None else seed
    rng = random.Random(seed)
    out: dict = {"weights": weights, "start": start, "seed": seed, "exam": [], "practice": []}
    levels: dict = {}
    for t in load_tasks(work):
        levels.setdefault(t["level"], []).append(t["id"])
    for level, ids in sorted(levels.items()):
        fresh = [i for i in ids if i not in seen]
        if len(fresh) < exam:
            raise ValueError(f"level {level}: only {len(fresh)} tasks that {start} never practised; "
                             f"start from {UNTRAINED} or add tasks")
        examined = rng.sample(fresh, exam)
        rest = [i for i in ids if i not in examined]
        if len(rest) < practice:
            raise ValueError(f"level {level}: only {len(rest)} tasks left to practise")
        out["exam"] += sorted(examined)
        out["practice"] += sorted(rng.sample(rest, practice))
    with open(work / "draws.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


# ── lessons (ltsu) ────────────────────────────────────────────────────────
# Training material is only her own passing practice answers (Azrael,
# 2026-12-14/16): from tasks in a draw's practice part (so they count as
# practised and are never examined), the try that built, re-checked against
# every test here, and only where she closed her thought herself. A thought
# cut at its budget ends with a close line the harness wrote, not her words.
CLOSE_LINES = (CLOSE_FILE, CLOSE_PATCH, CLOSE_NOTES)


def harness_closed(thought: str) -> bool:
    from gaia_common.utils.codemind_edit import CLOSE_LINE
    end = (thought or "").rstrip()[-200:]
    return any(line in end for line in CLOSE_LINES + (CLOSE_LINE,))


def lessons(work: Path, weights: str, results: list) -> tuple:
    """(lesson rows for train_core_thinking.py, counts of what was left out)."""
    practice = set(load_draws(work)[weights]["practice"])
    tasks = {t["id"]: t for t in load_tasks(work)}
    rows, left = [], {"not in the practice part": 0, "not built": 0, "fails a test here": 0,
                      "thought cut at its budget": 0, "no thought": 0}
    for path in results:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] not in practice:
                left["not in the practice part"] += 1
                continue
            last = row["tries"][-1]
            if row["outcome"] != "built" or last["outcome"] != "built":
                left["not built"] += 1
                continue
            task = tasks[row["id"]]
            code = attempt_code(task, last["answer"])
            if code is None or not run_tests(task, code, ("keep", "visible", "hidden"))[0]:
                left["fails a test here"] += 1
                continue
            thought = (last.get("thought") or "").strip()
            if not thought:
                left["no thought"] += 1
            elif harness_closed(thought):
                left["thought cut at its budget"] += 1
            else:
                rows.append({"messages": [{"role": "user", "content": last["prompt"]}], "thought": thought,
                             "answer": last["answer"].strip(), "closed": True, "task": row["id"],
                             "level": row["level"], "round": last["round"], "source": Path(path).name})
    return rows, left


# An exam measures the weights, so its answers are close to the most likely
# ones: at 0.6 one run of 30 couldn't tell two kinds of feedback apart (7
# better, 7 worse, 16 the same; 44cn part 4, 2026-12-16). Not 0: in thinking
# mode greedy decoding can loop. Practice keeps its variety, which is how she
# finds answers to learn from.
PRACTICE_TEMPS = "0.6,0.6,0.7"
EXAM_TEMPS = "0.2"

# --temps auto (Azrael, 2026-12-16): start at 0.2 and steer by what her last
# try showed: stuck, more creativity; chaos, less. Read from her code and the
# given tests only, never the hidden ones, so it is fair on an exam too.
AUTO_START, AUTO_LOW, AUTO_HIGH = 0.2, 0.1, 0.8
_RANK = {"no usable code": 0, "breaks what worked": 1, "visible tests fail": 2, NAMES_UNDEFINED: 2.5,
         "hidden tests fail": 3, "built": 3}     # hidden and built look alike from what she may see


def next_temperature(t: float, before: str, now: str, repeated: bool) -> tuple:
    """(temperature for the next try, why)."""
    if repeated:
        t, why = t + 0.2, "the same code again: more room"
    elif now == "no usable code" or (before and _RANK[now] < _RANK[before]):
        t, why = t - 0.15, "less steady than before: less room"
    elif before and _RANK[now] > _RANK[before]:
        why = "better than before: kept"
    else:
        t, why = t + 0.1, "the same kind of failure: a little more room"
    return round(min(AUTO_HIGH, max(AUTO_LOW, t)), 2), why


def run(work: Path, mind: str, levels: list, only: list, rounds: int, temps: list, think: bool,
        label: str = "", extra: int = 0, parallel: int = 1) -> None:
    import self_repair_practice as practice
    tasks = load_tasks(work, levels, only)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    room = os.environ.get("PRACTICE_ANSWER_TOKENS", "2048")
    path = work / (f"results-{mind}-r{rounds}{'-think' if think else ''}{'' if room == '2048' else '-a' + room}"
                   f"{'-tools' if tools_on() else ''}"
                   f"{'' if os.environ.get('PRACTICE_SHOW_CHANGED', '1') == '0' else '-chg'}"
                   f"{'-self' if self_tests_on() else ''}{'-names' if names_on() else ''}{('-named' if named_on() else '-docs' if docs_only() else '-lookup') if lookup_on() else ''}{'-unread' if unread_on() else ''}{'-' + label if label else ''}{'' if temps else '-tauto'}{f'-x{extra}' if extra else ''}-{stamp}.jsonl")
    rows, lock = [], threading.Lock()

    def one(task: dict) -> None:
        from gaia_common.utils import codemind_edit
        practice.set_close_line(((CLOSE_NOTES if notes_on() else codemind_edit.CLOSE_LINE) if tools_on()
                                 else CLOSE_PATCH) if task.get("start") else CLOSE_FILE)
        try:
            row = run_task(task, lambda p, t: practice._ask(mind, p, t, think), rounds, temps, extra)
        except Exception as e:  # noqa: BLE001 - the engine failed, not her: not scored
            print(f"L{task['level']} {task['id']}: not scored ({type(e).__name__}: {str(e)[:160]})", flush=True)
            return
        with lock:
            rows.append(row)
            with open(path, "a", encoding="utf-8") as fh:   # as it goes: a stalled run keeps what it has
                fh.write(json.dumps(row) + "\n")
            print(f"L{row['level']} {row['id']}: {' -> '.join(row['rounds'])} ({row['seconds']}s)", flush=True)

    # Tasks side by side (995m.5): the engine decodes them together, each in
    # its own slot. Each task's calls stay in order; only tasks overlap.
    if parallel <= 1:
        for task in tasks:
            one(task)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            list(pool.map(one, tasks))
    print(f"\n{summary(rows)}\nscored {len(rows)} of {len(tasks)}; {path.name}")
    if rows:   # graded too: built or not hides how close she came (2026-12-18)
        near(work, [path], quiet=True)


def check(work: Path, levels: list, only: list) -> int:
    """Every task can be built, and isn't already: its solution passes
    everything, the code as it is fails the visible and the hidden tests."""
    bad = 0
    tasks = load_tasks(work, levels, only)
    for task in tasks:
        problems = []
        for which in ("keep", "visible", "hidden"):
            if task.get(which):
                ok, out = run_tests(task, task["solution"], (which,))
                if not ok:
                    problems.append(f"the solution fails {which}:\n{failure(out)}")
        if task.get("start"):
            ok, out = run_tests(task, task["start"], ("keep",))
            if not ok:
                problems.append(f"the code as it is fails keep:\n{failure(out)}")
        for which in ("visible", "hidden"):
            if run_tests(task, task.get("start") or "", (which,))[0]:
                problems.append(f"{which} passes before anything is built")
        if task.get("start") and tools_on():
            why = functions_carry(task)
            if why:
                problems.append(f"the functions tool can't carry the solution: {why}")
        bad += bool(problems)
        print(f"L{task['level']} {task['id']}: {'ok' if not problems else 'PROBLEM: ' + '; '.join(problems)}", flush=True)
    print(f"\n{len(tasks) - bad} of {len(tasks)} tasks ok")
    return 1 if bad or not tasks else 0


def functions_carry(task: dict) -> str:
    """Whether the functions tool can make the solution from the start: every
    definition of the solution that differs, given as one answer, must pass
    every test. A check of the tool, not of her."""
    from gaia_common.utils.codemind_edit import apply_functions
    sol, start = ast.parse(task["solution"]), ast.parse(task["start"])
    before = {getattr(n, "name", None) or ast.unparse(n): ast.unparse(n) for n in start.body}
    parts = []
    for n in sol.body:
        if isinstance(n, ast.ClassDef) and n.name in before:
            old = {getattr(m, "name", None) or ast.unparse(m): ast.unparse(m)
                   for m in next(c for c in start.body if getattr(c, "name", "") == n.name).body}
            body = [ast.unparse(m) for m in n.body
                    if old.get(getattr(m, "name", None) or ast.unparse(m)) != ast.unparse(m)
                    and not (isinstance(m, ast.Expr) and isinstance(getattr(m, "value", None), ast.Constant))]
            start_cls = next(c for c in start.body if getattr(c, "name", "") == n.name)
            line = ast.unparse(ast.ClassDef(n.name, n.bases, n.keywords, [ast.Pass()], n.decorator_list,
                                            type_params=[])).rsplit("\n", 1)[0]
            if ast.unparse(start_cls).split(":\n", 1)[0] != ast.unparse(n).split(":\n", 1)[0]:
                body = body or ["pass"]
            if body:
                parts.append(line + "\n" + "\n".join("    " + ln if ln else ln
                                                    for b in body for ln in b.splitlines()))
        elif before.get(getattr(n, "name", None) or ast.unparse(n)) != ast.unparse(n):
            parts.append(ast.unparse(n))
    code, why, _ = apply_functions(task["start"], "\n\n".join(parts) + "\n")
    if code is None:
        return why
    for which in ("keep", "visible", "hidden"):
        ok, out = run_tests(task, code, (which,))
        if not ok:
            return f"{which} fails:\n{failure(out)}"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("draw")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", required=True, help="name for the weights this run will train")
    p.add_argument("--start", default=UNTRAINED, help="the weights the training starts from")
    p.add_argument("--exam", type=int, default=10, help="tasks per level")
    p.add_argument("--practice", type=int, default=10, help="tasks per level")
    p.add_argument("--seed", type=int)
    p = sub.add_parser("lessons", help="her passing practice answers, as training rows")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--draw", required=True, help="the weights these lessons train (their draw's practice part)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("results", type=Path, nargs="+")
    p = sub.add_parser("near")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("results", type=Path, nargs="+", help="results files of a run")
    for name in ("check", "run"):
        p = sub.add_parser(name)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--levels", default="", help="e.g. 1,2 (default: all)")
        p.add_argument("--only", default="", help="task ids, comma-separated")
        if name == "run":
            p.add_argument("--draw", help="only the tasks drawn for these weights")
            p.add_argument("--part", choices=("exam", "practice"), default="exam")
            p.add_argument("--mind", choices=("prime", "core"), default="prime")
            p.add_argument("--rounds", type=int, default=3)
            p.add_argument("--extra", type=int, default=0,
                           help="up to this many more tries, each only while the last try got further")
            p.add_argument("--temps", default=None,
                           help=f"temperature per round, the last repeats (default {PRACTICE_TEMPS}; "
                                f"{EXAM_TEMPS} for --part exam), or auto: from {AUTO_START}, steered by "
                                "what each try showed")
            p.add_argument("--think", action="store_true", help="Prime thinks before answering")
            p.add_argument("--parallel", type=int, default=int(os.environ.get("PRACTICE_PARALLEL", "1")),
                           help="tasks at once (the engine's slots; default 1, or PRACTICE_PARALLEL)")
    a = ap.parse_args()
    if a.cmd == "draw":
        d = draw(a.work, a.weights, a.start, a.exam, a.practice, a.seed)
        print(f"{d['weights']} from {d['start']}, seed {d['seed']}\nexam: {', '.join(d['exam'])}\n"
              f"practice: {', '.join(d['practice'])}")
        return 0
    if a.cmd == "lessons":
        rows, left = lessons(a.work, a.draw, a.results)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} lessons to {a.out}; left out: "
              + ", ".join(f"{k} {v}" for k, v in left.items() if v))
        return 0
    if a.cmd == "near":
        near(a.work, a.results)
        return 0
    levels = [int(x) for x in a.levels.split(",") if x]
    only = [x for x in a.only.split(",") if x]
    if a.cmd == "check":
        return check(a.work, levels, only)
    if a.draw:
        drawn = load_draws(a.work)[a.draw][a.part]
        only = [i for i in drawn if not only or i in only]
    temps = a.temps or (EXAM_TEMPS if a.draw and a.part == "exam" else PRACTICE_TEMPS)
    run(a.work, a.mind, levels, only, a.rounds, [] if temps == "auto" else [float(t) for t in temps.split(",")],
        a.think,
        label="exam" if a.draw and a.part == "exam" else "", extra=a.extra, parallel=a.parallel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
