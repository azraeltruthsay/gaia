#!/usr/bin/env python3
"""CodeMind training examples from injected bugs (wcxz.3).

Real fixes with tests are few (scripts/self_repair_practice.py examples). Here
a copy of today's candidate code gets one small bug at a time inside a
function (a flipped comparison, and/or swapped, a dropped `not`, True/False, an
off-by-one); the module's own tests run; when they catch it, the example is
CodeMind's fix prompt with that failing test and the patch that undoes it.
Bugs the tests don't catch are discarded: every example is verified.

  docker run --rm --tmpfs /shared -v $PWD:/repo:ro -v $PWD/knowledge:/knowledge:ro \\
    -v OUT:/work --entrypoint python localhost:5000/gaia-core:local \\
    /repo/scripts/codemind_mutations.py --work /work [--max 400]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path[:0] = ["/repo/scripts", "/repo/candidates/gaia-common"]
import self_repair_practice as P  # noqa: E402

PKGS = {"gaia-core": "gaia_core", "gaia-common": "gaia_common", "gaia-mcp": "gaia_mcp"}
MAX_FUNC_LINES = 80
PER_FUNCTION = 2
PER_MODULE = 4
TEST_TIMEOUT = 90

# (pattern, replacement): one occurrence on one line, inside a function
MUTATIONS = [
    (r" == ", " != "), (r" != ", " == "), (r" < ", " >= "), (r" > ", " <= "),
    (r" <= ", " > "), (r" >= ", " < "), (r" not in ", " in "), (r"(?<!not) in (?=\w)", " not in "),
    (r" and ", " or "), (r" or ", " and "), (r"\bnot ", ""), (r"\bTrue\b", "False"),
    (r"\bFalse\b", "True"), (r" \+ 1\b", ""), (r" - 1\b", ""), (r"\[0\]", "[-1]"), (r"\[-1\]", "[0]"),
    (r"\bis None\b", "is not None"), (r"\bis not None\b", "is None"), (r"\bbreak\b", "continue"),
]


def _functions(src: str):
    """(name, first_line, last_line) of functions of at most MAX_FUNC_LINES lines."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
            body_start = node.body[0].lineno
            if isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None),
                                                                 ast.Constant) and len(node.body) > 1:
                body_start = node.body[1].lineno  # skip the docstring
            if node.end_lineno - node.lineno <= MAX_FUNC_LINES:
                out.append((node.name, body_start, node.end_lineno))
    return out


def _tests_for(tree: Path, pkg_dir: str, module: str) -> list:
    """Test files in the package that import `module` (dotted)."""
    parent, _, leaf = module.rpartition(".")
    rx = re.compile(rf"(?:import\s+{re.escape(module)}\b|from\s+{re.escape(module)}\s+import|"
                    rf"from\s+{re.escape(parent)}\s+import\s+[^\n]*\b{re.escape(leaf)}\b)")
    tests_dir = tree / "candidates" / pkg_dir / "tests"
    hits = []
    for t in tests_dir.rglob("test_*.py"):
        try:
            if rx.search(t.read_text(encoding="utf-8", errors="ignore")):
                hits.append(t)
        except OSError:
            pass
    return sorted(hits)[:4]


def _run(tree: Path, pkg_dir: str, tests: list) -> tuple:
    env = dict(os.environ, PYTHONPATH=":".join(str(tree / "candidates" / d) for d in PKGS))
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            *map(str, tests)], cwd=tree / "candidates" / pkg_dir, env=env,
                           capture_output=True, text=True, timeout=TEST_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return r.returncode == 0, (r.stdout + r.stderr)[-6000:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude", type=Path, help="JSON list of 'pkg-dir/path.py::function' (or ::*) held out")
    a = ap.parse_args()
    from gaia_common.utils.codemind_engine import CodeMindEngine
    from gaia_common.utils.codemind_issues import excerpt

    held = set(json.loads(a.exclude.read_text())) if a.exclude else set()
    rnd = random.Random(a.seed)
    tree = a.work / "tree"
    if not tree.exists():
        for d in PKGS:
            shutil.copytree(f"/repo/candidates/{d}", tree / "candidates" / d,
                            ignore=shutil.ignore_patterns("data", ".mypy_cache", ".ruff_cache", "__pycache__",
                                                          "*.egg-info", ".pytest_cache"))
    out = a.work / "examples.jsonl"
    done = {json.loads(ln)["id"] for ln in out.open()} if out.exists() else set()
    clean_cache: dict = {}
    sources = []
    for d, pkg in PKGS.items():
        for f in sorted((tree / "candidates" / d / pkg).rglob("*.py")):
            module = ".".join(f.relative_to(tree / "candidates" / d).with_suffix("").parts)
            tests = _tests_for(tree, d, module)
            if tests:
                sources.append((d, f, module, tests))
    rnd.shuffle(sources)
    print(f"{len(sources)} modules with tests", flush=True)
    kept = len(done)
    tried = 0
    started = time.time()
    with out.open("a", encoding="utf-8") as fh:
        for d, f, module, tests in sources:
            if kept >= a.max:
                break
            key = (d, tuple(tests))
            if key not in clean_cache:
                clean_cache[key] = _run(tree, d, tests)[0]
            if not clean_cache[key]:
                continue  # its tests don't pass as they are
            original = f.read_text(encoding="utf-8")
            lines = original.splitlines(keepends=True)
            rel = str(f.relative_to(tree))
            short = rel.removeprefix("candidates/")
            if f"{short}::*" in held:
                continue
            funcs = [fn for fn in _functions(original) if f"{short}::{fn[0]}" not in held]
            rnd.shuffle(funcs)
            in_module = sum(1 for x in done if x.startswith(module + ":"))
            for name, first, last in funcs[:6]:
                if in_module >= PER_MODULE:
                    break
                spots = [(i, pat, rep) for i in range(first - 1, last) for pat, rep in MUTATIONS
                         if re.search(pat, lines[i].split("#")[0]) and not lines[i].lstrip().startswith(("#", '"', "'"))]
                rnd.shuffle(spots)
                made = 0
                for i, pat, rep in spots[:4]:
                    if made >= PER_FUNCTION or in_module >= PER_MODULE or kept >= a.max:
                        break
                    ex_id = f"{module}:{name}:{i + 1}:{pat}"
                    if ex_id in done:
                        continue
                    buggy_line = re.sub(pat, rep, lines[i], count=1)
                    buggy = "".join(lines[:i]) + buggy_line + "".join(lines[i + 1:])
                    try:
                        ast.parse(buggy)
                    except SyntaxError:
                        continue
                    tried += 1
                    f.write_text(buggy, encoding="utf-8")
                    try:
                        passed, output = _run(tree, d, tests)
                    finally:
                        f.write_text(original, encoding="utf-8")
                    if passed is not False:
                        continue  # the tests don't catch it (or hung): no example
                    shown = buggy if len(buggy) <= P.LARGE_FILE else excerpt(buggy, name)
                    answer = P.gold_patch(buggy, original, shown or "")
                    if not shown or not answer:
                        continue
                    issue = f"This test fails:\n{P._failure(output)}"
                    if rnd.random() < 0.6:  # sometimes she knows the place, sometimes not
                        issue = f"The bug is in {name}(). " + issue
                    prompt = CodeMindEngine.build_fix_prompt(file_path=rel, issue_description=issue,
                                                             file_content=shown, patch_mode=True)
                    fh.write(json.dumps({"id": ex_id, "kind": "codemind_patch_injected", "messages": [
                        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}) + "\n")
                    fh.flush()
                    kept += 1
                    made += 1
                    in_module += 1
                    print(f"[{kept}] {module}.{name} line {i + 1}: {pat!r} -> {rep!r}", flush=True)
    print(f"{kept} examples ({tried} bugs tried) in {round(time.time() - started)}s -> {out}")


if __name__ == "__main__":
    main()
