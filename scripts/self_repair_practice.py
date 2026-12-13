#!/usr/bin/env python3
"""Self-repair practice set (a0aw): can she fix a known bug?

Each case is a past commit that fixed one function in one file and shipped a
test. She gets what CodeMind would get: the pre-fix code (the whole file, or
the function if the file is large), the commit's subject as the issue, and
the failing test's output; she answers through CodeMind's own fix prompt and
patch path. The commit's tests, run on her version, score it.

This is easier than the real loop (she is told the place and has a failing
test), so it is an upper bound on what she can do today.

  # host: build the workspaces (git archive per case)
  python3 scripts/self_repair_practice.py prepare --out DIR [--commits a b ...]
  # Docker (gaia-core image, gaia-network): check each case, then score her
  docker run --rm --network gaia-network --tmpfs /shared \\
    -v $PWD:/repo:ro -v $PWD/knowledge:/knowledge:ro -v DIR:/work \\
    --entrypoint python localhost:5000/gaia-core:local \\
    /repo/scripts/self_repair_practice.py run --work /work [--mind core|prime]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PKGS = ("candidates/gaia-core", "candidates/gaia-common", "candidates/gaia-mcp")
MAX_SRC_LINES = int(os.environ.get("PRACTICE_MAX_LINES", "40"))  # changed lines in the fixed file
LARGE_FILE = 30000          # like CodeMind: past this she sees the function only
TEST_TIMEOUT = 180
MINDS = {"core": "http://gaia-core:8092", "prime": "http://gaia-prime:7777",
         "groq": "https://api.groq.com/openai"}  # the teacher, as a ceiling for the others
CLOSE_LINE = os.environ.get("PRACTICE_CLOSE_LINE",
                            "That's my thinking time. Now the patch, as SEARCH/REPLACE blocks only:")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_KEY_FILE = Path(os.environ.get("GROQ_KEY_FILE", "/run/secrets/groq_api_key"))

# Small single-function fixes with tests (2026-10/12). `prepare` skips any
# that don't fit; `run` drops any whose tests don't fail before and pass after.
DEFAULT_COMMITS = """
23dc7d3 49d07df ec3253a cb677f5 412ce56 bdf1224 127c378 382c27c 1715358 7c66fb0
db1f869 63cba8f bb8a842 d755c94 11ffdda 0ab4380 08b5190 05ab27a 8b7bc6a e73938e
c98f374 50df291 aeed928 78ddcf7 0171664 ef002bd 0878baa aad4356 9cec683 caacbfa
afee5b4 a6b2e03 d098434 2c25238 3673036 3b6c3ff 1b909d4 f664a8b 999d331 0e40bc4
""".split()


# ── host side ─────────────────────────────────────────────────────────────
def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def _changed_function(commit: str, src: str) -> str:
    """The function the fix changed, from the diff's hunk headers (one only)."""
    names = set()
    for line in _git("show", "-U0", "--format=", commit, "--", src).splitlines():
        m = re.match(r"^@@ .* @@\s*(?:async\s+)?def\s+(\w+)", line)
        if m:
            names.add(m.group(1))
        elif line.startswith("@@"):
            m = re.search(r"@@\s*.*?\b(?:def|class)\s+(\w+)", line)
            names.add(m.group(1) if m else "")
    return names.pop() if len(names) == 1 else ""


def prepare(out: Path, commits: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kept = 0
    for c in commits:
        files = [f for f in _git("show", "--name-only", "--format=", c).splitlines() if f.startswith(PKGS)]
        src = [f for f in files if f.endswith(".py") and "/tests/" not in f]
        tests = [f for f in files if f.endswith(".py") and "/tests/" in f and Path(f).name.startswith("test_")]
        if len(src) != 1 or not tests:
            print(f"skip {c}: {len(src)} source files, {len(tests)} tests")
            continue
        numstat = _git("show", "--numstat", "--format=", c, "--", src[0]).split()
        if sum(int(x) for x in numstat[:2]) > MAX_SRC_LINES:
            print(f"skip {c}: change too large")
            continue
        func = _changed_function(c, src[0])
        small = len(_git("show", f"{c}~1:{src[0]}")) <= LARGE_FILE
        if not func and not small:
            print(f"skip {c}: a large file and the change isn't inside one function")
            continue
        ws = out / c
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir()
        tar = ws / "tree.tar"
        with open(tar, "wb") as fh:
            subprocess.run(["git", "archive", c, *PKGS], check=True, stdout=fh)
        with tarfile.open(tar) as t:
            t.extractall(ws / "tree", filter="data")
        tar.unlink()
        (ws / "fixed.py").write_text(_git("show", f"{c}:{src[0]}"))
        (ws / "before.py").write_text(_git("show", f"{c}~1:{src[0]}"))
        subject = _git("log", "-1", "--format=%s", c).strip()
        (ws / "case.json").write_text(json.dumps(
            {"commit": c, "subject": subject, "src": src[0], "tests": tests, "function": func}, indent=1))
        kept += 1
        print(f"case {c}: {src[0].split('/')[-1]}::{func or '(whole file)'}  ({subject[:70]})")
    print(f"{kept} cases prepared in {out}")


# ── container side ────────────────────────────────────────────────────────
def _pytest(ws: Path, case: dict, code: str) -> tuple:
    """(passed, output) for the case's tests with `code` as the source file."""
    tree = ws / "tree"
    (tree / case["src"]).write_text(code)
    env = dict(os.environ, PYTHONPATH=f"{tree}/candidates/gaia-core:{tree}/candidates/gaia-common:{tree}/candidates/gaia-mcp")
    tests = [str(tree / t) for t in case["tests"]]
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests],
                           cwd=tree / case["tests"][0].split("/tests/")[0], env=env,
                           capture_output=True, text=True, timeout=TEST_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return r.returncode == 0, (r.stdout + r.stderr)[-6000:]


def _failure(out: str) -> str:
    """The lines of a pytest failure that say what went wrong."""
    keep = [ln for ln in out.splitlines()
            if ln.startswith(("E ", ">", "FAILED")) or re.match(r"^\S+\.py:\d+:", ln)]
    return "\n".join(keep[-25:])[:2500]


def _adapter_call(mind: str, name=None, check: bool = False):
    """Set the engine's active adapter, or (check) return the active one."""
    from urllib.request import Request, urlopen
    url = f"{MINDS[mind]}/adapter/" + ("status" if check else "set")
    data = None if check else json.dumps({"name": name}).encode()
    with urlopen(Request(url, data=data, headers={"Content-Type": "application/json"}),
                 timeout=900) as resp:
        return json.loads(resp.read().decode()).get("active") if check else None


def _ask(mind: str, prompt, temperature: float = 0.1, think: bool = False) -> str:
    """_ask_once, on the adapter PRACTICE_ADAPTER names when it is set.

    The engine's adapter is one setting shared by every client: in run 11
    (2026-12-11) a CodeMind sleep task cleared it mid-run, and 7 of 12 cases
    were answered by the base model. So the adapter is set before each
    request and checked after it; an answer given while it may have been
    off is asked again."""
    want = os.environ.get("PRACTICE_ADAPTER", "")
    if not want or mind == "groq":
        return _ask_once(mind, prompt, temperature, think)
    for _ in range(5):
        _adapter_call(mind, want)
        answer = _ask_once(mind, prompt, temperature, think)
        if _adapter_call(mind, check=True) == want:
            return answer
        print(f"  adapter {want} was switched off during the answer: asking again", flush=True)
    raise RuntimeError(f"adapter {want} kept being switched off")


def _ask_once(mind: str, prompt, temperature: float = 0.1, think: bool = False) -> str:
    """`prompt` is the first message, or the whole conversation so far. With
    `think`, Prime opens a thought first (the engine writes the <think>)."""
    import time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    # Thinking needs room: at 4096 she often ran out mid-thought and answered
    # nothing (5 of 8 unapplied patches with thinking, 2026-12-11). Prime has 16k.
    headers, model = {"Content-Type": "application/json"}, mind
    max_tokens = int(os.environ.get("PRACTICE_THINK_TOKENS", "8192")) if think else 2048
    # A thought budget (engine 4fdeff1) caps the thought alone, and the
    # answer keeps 2048 tokens after it: a shared max_tokens let a long
    # thought leave no room for the patch.
    budget = int(os.environ.get("PRACTICE_THOUGHT_BUDGET", "0")) if think else 0
    if budget:
        max_tokens = budget + 2048
    if mind == "groq":  # its free tier allows 1000 output tokens a minute
        headers.update({"Authorization": f"Bearer {GROQ_KEY_FILE.read_text().strip()}",
                        "User-Agent": "gaia-client"})
        model, max_tokens = GROQ_MODEL, 700
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if think and mind != "groq":
        body["chat_template_kwargs"] = {"enable_thinking": True, "native_thinking": True}
        if budget:
            body["chat_template_kwargs"]["thinking_budget"] = budget
            # Said where her thought is cut: the format rule at the end of the
            # prompt fades over 3000 tokens of thinking, and 13 of 21 unapplied
            # answers were a plain code block (runs 10-11). Engine: thinking_close_text.
            body["chat_template_kwargs"]["thinking_close_text"] = CLOSE_LINE
    # Stream from a local engine: its non-streaming proxy gives up after 300 s,
    # which long thinking passes (502s, 2026-12-11); a stream only needs tokens
    # to keep coming.
    stream = mind != "groq"
    if stream:
        body["stream"] = True
    data = json.dumps(body).encode()
    for _ in range(40):
        try:
            with urlopen(Request(f"{MINDS[mind]}/v1/chat/completions", headers=headers, data=data),
                         timeout=900) as resp:
                body = _read_stream(resp) if stream else json.loads(resp.read().decode())
            break
        except HTTPError as e:
            if e.code != 429:
                raise
            wait = float(e.headers.get("retry-after") or 30)
            print(f"  429: waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
    else:
        raise RuntimeError("rate limited too long")
    text = body.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
    if "</think>" in text:  # the opening tag may be in the prompt, not the answer
        text = text.rsplit("</think>", 1)[1]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _read_stream(resp) -> dict:
    """An OpenAI-style event stream, gathered into the shape of a whole reply.
    Thinking that arrives as reasoning_content is put back in front of the
    answer, closed with </think>, the way the whole reply carries it."""
    thought, answer = [], []
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        try:
            delta = (json.loads(chunk).get("choices") or [{}])[0].get("delta") or {}
        except ValueError:
            continue
        thought.append(delta.get("reasoning_content") or "")
        answer.append(delta.get("content") or "")
    text = "".join(answer)
    if "".join(thought):
        text = "".join(thought) + "</think>" + text
    return {"choices": [{"message": {"content": text}}]}


def _issue(case: dict, out_before: str) -> str:
    """The task as she sees it. "Make this test pass", not "this test fails":
    shown one error as the bug, Prime found a second failing check in the same
    test and set it aside as out of scope (run 10, c98f374)."""
    where = f"The bug is in {case['function']}(). " if case["function"] else ""
    return f"{case['subject']}\n{where}Make this test pass:\n{_failure(out_before)}"


def _first_error(failure: str) -> str:
    """The first error line of a failure: what fails first."""
    for ln in (failure or "").splitlines():
        if ln.startswith("E "):
            return ln[1:].strip()[:200]
    return (failure or "").strip().splitlines()[0][:200] if (failure or "").strip() else ""


_FAIL_AT = re.compile(r"^(\S+\.py):(\d+): \w*(?:Error|Exception)", re.M)


def _made_progress(before: str, after: str) -> bool:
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
    return _first_error(after) != _first_error(before)


def _issue_progress(case: dict, failure: str, done: list, test_src: str) -> str:
    """The task after a round made progress: what's fixed (and kept in the
    code below), what fails now, and the goal, which hasn't changed."""
    where = f"The bug is in {case['function']}(). " if case["function"] else ""
    fixed = "".join(f"- {d}\n" for d in done)
    text = (f"{case['subject']}\n{where}Make this test pass. Your earlier patch is kept in the code "
            f"below; it fixed:\n{fixed}What still fails:\n{failure}")
    return text + (f"\n\nThe failing test:\n{test_src}" if test_src else "")


def _result(outcome: str, why: str) -> str:
    if outcome == "declined":
        return "You declined. Make your best fix from the test output above."
    if outcome == "patch didn't apply":
        return f"It didn't apply: {why}"
    return f"It applied, but the test still fails:\n{why}"


def _change_key(answer: str, patched) -> str:
    """What a try changed, for spotting a repeat: the patched code when it
    applied (so whitespace or a reworded SEARCH doesn't hide a repeat), else
    the answer with blank space ignored."""
    return patched if patched is not None else "unapplied:" + " ".join((answer or "").split())


def retry_prompt(prompt: str, history: list, same_as: int = 0) -> str:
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
            "- Copy every SEARCH line exactly from the code above, not from your earlier tries.\n"
            "- The tests are correct; fix the code, not the tests.\n"
            "- Reply with SEARCH/REPLACE blocks only: no questions, no options, no explanation.")


def failing_test_source(ws: Path, case: dict, out: str, limit: int = 2500) -> str:
    """The source of the first failing test, from pytest's FAILED line: what the
    code is expected to do, which the stripped error lines alone often don't say."""
    import ast
    m = re.search(r"FAILED (\S+?\.py)::(\S+)", out)
    if not m:
        return ""
    name = m.group(2).split("::")[-1].split("[")[0]
    for t in case["tests"]:
        path = ws / "tree" / t
        if not path.is_file() or not t.endswith(m.group(1).split("/")[-1]):
            continue
        src = path.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return (ast.get_source_segment(src, node) or "")[:limit]
    return ""


def run(work: Path, mind: str, rounds: int = 1, only: list | None = None, show_test: bool = False,
        think: bool = False, temps: list | None = None, fuzzy: bool = False,
        build_on: bool = False) -> None:
    temps = temps or [0.1]
    sys.path[:0] = ["/repo/candidates/gaia-common"]
    from gaia_common.utils.codemind_engine import CodeMindEngine
    from gaia_common.utils.codemind_issues import excerpt
    from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks

    results = []
    for ws in sorted(p for p in work.iterdir() if (p / "case.json").is_file()):
        if only is not None and ws.name not in only:
            continue
        case = json.loads((ws / "case.json").read_text())
        before, fixed = (ws / "before.py").read_text(), (ws / "fixed.py").read_text()
        ok_fixed, _ = _pytest(ws, case, fixed)
        ok_before, out_before = _pytest(ws, case, before)
        row = {"commit": case["commit"], "file": case["src"].split("/")[-1], "function": case["function"]}
        if not ok_fixed or ok_before:
            row["valid"] = False
            row["why"] = "tests fail with the real fix" if not ok_fixed else "tests pass before the fix"
            results.append(row)
            print(f"{case['commit']}: not a case ({row['why']})", flush=True)
            continue
        shown = before if len(before) <= LARGE_FILE else excerpt(before, case["function"])
        if not shown:
            row.update(valid=False, why=f"{case['function']}() is too large to show (CodeMind wouldn't try)")
            results.append(row)
            print(f"{case['commit']}: not a case ({row['why']})", flush=True)
            continue
        issue = _issue(case, out_before)
        test_src = failing_test_source(ws, case, out_before) if show_test else ""
        if test_src:
            issue += f"\n\nThe failing test:\n{test_src}"
        prompt = CodeMindEngine.build_fix_prompt(file_path=case["src"], issue_description=issue,
                                                 file_content=shown, patch_mode=True)
        started, ask, tried, history = time.time(), prompt, [], []
        seen: dict = {}  # what each try changed -> its number in history
        base, base_fail, done = before, _failure(out_before), []  # what the next round starts from
        placed: list = []  # where fuzzy placed a near-copy, per block
        patcher = functools.partial(apply_patch, fuzzy=True, notes=placed) if fuzzy else apply_patch
        for rnd in range(1, rounds + 1):
            temp = temps[min(rnd, len(temps)) - 1]
            placed.clear()
            outcome, why, diff_lines, patched = _attempt(mind, ask, base, ws, case, row,
                                                         patcher, parse_patch_blocks, temp, think)
            same = seen.get(_change_key(row["answer"], patched)) if outcome != "fixed" else None
            if same and "error" not in row:
                # The same change as an earlier try: say so and ask once more,
                # rather than spend the round on it. A second repeat stands.
                row.setdefault("repeats", []).append({"round": rnd, "same_as": same})
                row.setdefault("answers", []).append(row["answer"])
                again = retry_prompt(prompt, history + [(row["answer"], outcome, why)], same_as=same)
                placed.clear()
                outcome, why, diff_lines, patched = _attempt(mind, again, base, ws, case, row,
                                                             patcher, parse_patch_blocks, temp, think)
            seen.setdefault(_change_key(row["answer"], patched), len(history) + 1)
            tried.append(outcome)
            row.setdefault("answers", []).append(row["answer"])
            if placed:
                row.setdefault("fuzzy", {})[str(rnd)] = list(placed)
            history.append((row["answer"], outcome, why))
            if outcome == "fixed" or "error" in row or rnd == rounds:
                break
            if build_on and outcome == "tests still fail" and patched is not None \
                    and _made_progress(base_fail, row.get("_failure") or why):
                # Progress: what failed first is fixed and something later
                # fails now. Keep her patch; the next failure is the job (8jmj).
                shown_now = patched if len(patched) <= LARGE_FILE else excerpt(patched, case["function"])
                if shown_now:
                    done.append(_first_error(base_fail))
                    base, base_fail = patched, row.get("_failure") or why
                    prompt = CodeMindEngine.build_fix_prompt(
                        file_path=case["src"], issue_description=_issue_progress(case, base_fail, done, test_src),
                        file_content=shown_now, patch_mode=True)
                    history.clear()
                    seen.clear()
                    row.setdefault("built_on", []).append(rnd)
                    ask = prompt
                    continue
            ask = retry_prompt(prompt, history)
        row.pop("_failure", None)
        row.update(valid=True, seconds=round(time.time() - started, 1), outcome=outcome, rounds=tried)
        if why:
            row["why"] = why
        if diff_lines is not None:
            row["diff_lines"] = diff_lines
        if outcome == "fixed":
            row["fixed_in_round"] = len(tried)
        results.append(row)
        print(f"{case['commit']} {row['file']}::{row['function']}: {row['outcome']}"
              f"{' in round ' + str(len(tried)) if rounds > 1 else ''} ({row['seconds']}s)"
              f"{'; built on round ' + ', '.join(map(str, row['built_on'])) if row.get('built_on') else ''}"
              f"{'; repeated a try in round ' + ', '.join(str(x['round']) for x in row['repeats']) if row.get('repeats') else ''}",
              flush=True)
    valid = [r for r in results if r.get("valid")]
    fixed = [r for r in valid if r.get("outcome") == "fixed"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = mind + (f"-r{rounds}" if rounds > 1 else "") + ("-think" if think else "") \
        + ("-test" if show_test else "") + ("-fuzzy" if fuzzy else "") + ("-buildon" if build_on else "") \
        + ("-only" if only is not None else "")
    (work / f"results-{tag}-{stamp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"\n{tag}: fixed {len(fixed)} of {len(valid)} valid cases "
          f"({len(results) - len(valid)} dropped); results-{tag}-{stamp}.jsonl")
    if rounds > 1:
        by = [sum(1 for r in fixed if r.get("fixed_in_round", 1) <= n) for n in range(1, rounds + 1)]
        print("fixed by round: " + ", ".join(f"{n}: {k}" for n, k in enumerate(by, 1)))


def _attempt(mind, ask, before, ws, case, row, apply_patch, parse_patch_blocks,
             temperature: float = 0.1, think: bool = False) -> tuple:
    """One answer, checked: (outcome, why, changed lines, patched code or None).
    The answer goes in row["answer"]."""
    try:
        answer = _ask(mind, ask, temperature, think)
    except Exception as e:  # noqa: BLE001 - a case the mind couldn't answer
        answer, row["error"] = "", str(e)[:200]
    row["answer"] = answer[:4000]
    if answer.startswith("CANNOT_FIX"):
        return "declined", None, None, None
    blocks, perr = parse_patch_blocks(answer)
    patched, aerr = (None, perr) if perr else apply_patch(before, blocks)
    if patched is None:
        return "patch didn't apply", aerr, None, None
    passed, out = _pytest(ws, case, patched)
    row["_failure"] = "" if passed else _failure(out)  # whole, for the progress check
    diff = sum(1 for a, b in zip(before.splitlines(), patched.splitlines()) if a != b) \
        + abs(len(before.splitlines()) - len(patched.splitlines()))
    return ("fixed", None, diff, patched) if passed else ("tests still fail", _failure(out)[:800], diff, patched)


def gold_patch(before: str, fixed: str, shown: str) -> str:
    """SEARCH/REPLACE blocks that turn `before` into `fixed`: each change with
    the least context (2 lines or more) that makes its SEARCH unique, all of
    it inside what she is shown. "" when that can't be done."""
    import difflib
    a, b = before.splitlines(keepends=True), fixed.splitlines(keepends=True)
    blocks = []
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(2):
        i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]  # context included
        for extra in range(0, 10):
            lo, hi = max(0, i1 - extra), min(len(a), i2 + extra)
            search = "".join(a[lo:hi])
            if search.strip() and before.count(search) == 1 and search in shown:
                break
        else:
            return ""
        replace = "".join(a[lo:i1]) + "".join(b[j1:j2]) + "".join(a[i2:hi])
        blocks.append((lo, hi, search, replace))
    for (_, h1, *_), (l2, *_) in zip(blocks, blocks[1:]):
        if l2 < h1:
            return ""  # overlapping context: one block would have to hold both
    return "\n".join(f"<<<<<<< SEARCH\n{s_.rstrip(chr(10))}\n=======\n{r.rstrip(chr(10))}\n>>>>>>> REPLACE"
                     for _, _, s_, r in blocks)


def examples(work: Path, out: Path) -> None:
    """Training examples: a verified case (tests fail before, pass with the
    fix), CodeMind's fix prompt, and the real fix as patch blocks."""
    sys.path[:0] = ["/repo/candidates/gaia-common"]
    from gaia_common.utils.codemind_engine import CodeMindEngine
    from gaia_common.utils.codemind_issues import excerpt
    from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks

    n = kept = 0
    with open(out, "a", encoding="utf-8") as fh:
        for ws in sorted(p for p in work.iterdir() if (p / "case.json").is_file()):
            n += 1
            case = json.loads((ws / "case.json").read_text())
            before, fixed = (ws / "before.py").read_text(), (ws / "fixed.py").read_text()
            shown = before if len(before) <= LARGE_FILE else excerpt(before, case["function"])
            if not shown:
                continue
            ok_fixed, _ = _pytest(ws, case, fixed)
            ok_before, out_before = _pytest(ws, case, before)
            if not ok_fixed or ok_before:
                continue
            answer = gold_patch(before, fixed, shown)
            blocks, perr = parse_patch_blocks(answer) if answer else ([], "no patch")
            patched, _ = (None, perr) if perr else apply_patch(before, blocks)
            if patched is None or patched.rstrip() != fixed.rstrip():
                print(f"{case['commit']}: gold patch doesn't reproduce the fix", flush=True)
                continue
            issue = _issue(case, out_before)
            prompt = CodeMindEngine.build_fix_prompt(file_path=case["src"], issue_description=issue,
                                                     file_content=shown, patch_mode=True)
            fh.write(json.dumps({"commit": case["commit"], "kind": "codemind_patch", "messages": [
                {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}) + "\n")
            kept += 1
            print(f"{case['commit']}: example ({len(blocks)} block(s))", flush=True)
    print(f"{kept} examples from {n} cases -> {out}")


def replay(work: Path, results: Path, fuzzy: bool = True) -> None:
    """Score the answers in a results file again, without asking anyone:
    e.g. to see what fuzzy placement would have recovered. Every answer a
    row recorded is tried (older runs kept only the last)."""
    sys.path[:0] = ["/repo/candidates/gaia-common"]
    from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks

    was = now = 0
    for line in results.read_text().splitlines():
        row = json.loads(line)
        ws = work / row["commit"]
        if not row.get("valid") or not (ws / "case.json").is_file():
            continue
        case = json.loads((ws / "case.json").read_text())
        before = (ws / "before.py").read_text()
        verdicts = []
        for answer in row.get("answers") or [row.get("answer", "")]:
            notes: list = []
            blocks, perr = parse_patch_blocks(answer)
            patched, aerr = (None, perr) if perr else apply_patch(before, blocks, fuzzy=fuzzy, notes=notes)
            if patched is None:
                verdicts.append(f"patch didn't apply ({aerr})")
                continue
            passed, _ = _pytest(ws, case, patched)
            verdicts.append(("fixed" if passed else "tests still fail") + (f" [{'; '.join(notes)}]" if notes else ""))
        fixed_now = any(v.startswith("fixed") for v in verdicts)
        was += row.get("outcome") == "fixed"
        now += fixed_now
        print(f"{row['commit']}: was {row.get('outcome')}; now {' | '.join(verdicts)}", flush=True)
    print(f"\nfixed: was {was}, now {now}{' (fuzzy)' if fuzzy else ''}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--commits", nargs="*", default=DEFAULT_COMMITS)
    r = sub.add_parser("run")
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--mind", choices=sorted(MINDS), default="core")
    r.add_argument("--rounds", type=int, default=1, help="tries, each told why the earlier ones failed")
    r.add_argument("--only", type=Path, help="JSON list of case commits to run (a subset)")
    r.add_argument("--show-test", action="store_true", help="show the failing test's source too")
    r.add_argument("--think", action="store_true", help="Prime thinks before answering")
    r.add_argument("--temps", default="0.1", help="temperature per round, e.g. 0.1,0.3,0.5 (last repeats)")
    r.add_argument("--fuzzy", action="store_true", help="place near-copied SEARCH text (codemind_patch fuzzy)")
    r.add_argument("--build-on", action="store_true",
                   help="a patch that fixed what failed first is kept; the next round starts from it")
    rp = sub.add_parser("replay", help="score a results file's answers again (no model)")
    rp.add_argument("--work", type=Path, required=True)
    rp.add_argument("--results", type=Path, required=True)
    rp.add_argument("--strict", action="store_true", help="exact SEARCH only, as recorded")
    e = sub.add_parser("examples")
    e.add_argument("--work", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.out, a.commits)
    elif a.cmd == "run":
        run(a.work, a.mind, a.rounds, json.loads(a.only.read_text()) if a.only else None, a.show_test,
            a.think, [float(t) for t in a.temps.split(",")], a.fuzzy, a.build_on)
    elif a.cmd == "replay":
        replay(a.work, a.results, not a.strict)
    else:
        examples(a.work, a.out)


if __name__ == "__main__":
    main()
