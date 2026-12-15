"""CodeMind's regression-test step (a0aw.8): a test written alongside the fix.

Syntax/lint/diff-size checks (codemind_validator) say a patch is well-formed;
the module's pre-existing tests (codemind_tests, a0aw.2) say nothing already
broke. Neither proves the specific bug is actually gone — only a test that
fails on the untouched original and passes once the fix is applied does that.

Pure helpers only, no side effects beyond the explicit write_test() call —
same shape as codemind_validator.py (pure checks) and codemind_patch.py
(pure parse/apply). The content this module validates is never executed
here; it is only ever run later, in the candidate container, by
codemind_tests.run_tests().
"""

from __future__ import annotations

import ast
import re
import time
from pathlib import Path
from typing import Tuple

from gaia_common.utils.codemind_validator import validate_syntax
from gaia_common.utils.skill_creator import slugify_pattern

_TEST_DEF = re.compile(r"^\s*(?:async\s+)?def\s+test_\w+", re.M)


_FENCED = re.compile(r"```[\w+-]*[ \t]*\n(.*?)\n[ \t]*```", re.S)   # paired left to right
_OPEN_FENCE = re.compile(r"```[\w+-]*[ \t]*\n(.*)\Z", re.S)


def extract_test_code(text: str) -> str:
    """The test module out of a reply that wraps it in a markdown fence or
    talks around it (bqzt: Prime added a fence though asked not to, and the
    whole test was discarded as a syntax error at the ``` line). The fenced
    block holding a `def test_` (the longest, if several); an unclosed fence
    runs to the end; with no fence, the text itself."""
    text = text or ""
    if "```" not in text:
        return text.strip()
    blocks = [b.strip() for b in _FENCED.findall(text) if b.strip()]
    if not blocks:
        tail = _OPEN_FENCE.search(text)   # an opening fence never closed
        blocks = [tail.group(1).strip()] if tail and _TEST_DEF.search(tail.group(1)) else []
    tests = [b for b in blocks if _TEST_DEF.search(b)]
    if tests:
        return max(tests, key=len)
    return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("```")).strip()


def validate_test_code(content: str, module: str) -> Tuple[bool, str]:
    """Is `content` plausible as a regression test for `module`?

    Requires: clean syntax (validate_syntax), at least one `def test_...`,
    and an import that names `module` or its parent package. Never executes
    the content — that happens only later, inside the candidate container.
    """
    content = (content or "").strip()
    if not content:
        return False, "empty response"
    syntax = validate_syntax(content, file_path="<regression_test>")
    if not syntax.passed:
        return False, f"syntax: {'; '.join(syntax.errors) or 'invalid'}"
    if not _TEST_DEF.search(content):
        return False, "no def test_... found"
    parent = module.rsplit(".", 1)[0] if "." in module else module
    try:
        tree = ast.parse(content)
    except SyntaxError as e:  # pragma: no cover - validate_syntax already caught this
        return False, f"syntax: {e}"
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    if not any(n == module or n == parent or module.startswith(n + ".") for n in names):
        return False, f"does not import {module}"
    return True, "ok"


_FAILED = re.compile(r"\b\d+ failed\b")
_ERRORED = re.compile(r"\b\d+ errors?\b|Interrupted|error during collection")


def reproduces(summary: str) -> Tuple[bool, str]:
    """Did a run against the untouched original fail the way a bug would?
    Only a test that ran and failed counts: an import error, a collection
    error or a broken fixture fails too, and proves nothing about the bug.
    Kept, such a test blocked every fix it came with (a0aw, gi-9ae943: it
    imported a module that doesn't exist)."""
    summary = summary or ""
    if _ERRORED.search(summary):
        return False, f"the test errored instead of failing: {summary[:120]}"
    if not _FAILED.search(summary):
        return False, f"no test failed: {summary[:120]}"
    return True, summary


def test_filename(hint: str) -> str:
    """test_codemind_<slug-of-hint>_<unix-ts>.py — unique per write, traceable
    back to the issue/detection that produced it."""
    return f"test_codemind_{slugify_pattern(hint)}_{int(time.time())}.py"


def write_test(root: Path, content: str, filename: str) -> Path:
    """Write content to <root>/tests/<filename> (creating tests/ if needed).
    Returns the absolute path."""
    tests_dir = Path(root) / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    path = tests_dir / filename
    path.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")
    return path


def imported_definitions(source: str, repo_root: Path, limit: int = 3000) -> str:
    """The code a module imports from the rest of the code base, as defined
    there: each name imported from gaia_common or gaia_core, and the
    module-level names those use (two steps). Empty when there is none.

    Her planted-bug test (2026-12-14) used a made-up fact type and a half-life
    of its own, because the prompt showed recency.py but not what
    halflife_seconds() does with an unknown type; it failed a correct fix three
    times, and she judged it right twice when asked."""
    try:
        tree = ast.parse(source or "")
    except SyntaxError:
        return ""
    wanted: dict = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in (
                "gaia_common", "gaia_core"):
            wanted.setdefault(node.module, []).extend(a.name for a in node.names if a.name != "*")
    parts, used = [], 0
    for module, names in wanted.items():
        service = "gaia-common" if module.startswith("gaia_common") else "gaia-core"
        base = Path(repo_root) / "candidates" / service / Path(*module.split("."))
        path = next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)
        if path is None:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            body = ast.parse(text).body
        except SyntaxError:
            continue
        defined = {}
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if isinstance(t, ast.Name):
                        defined[t.id] = node
        keep, step = {n for n in names if n in defined}, set(names) & set(defined)
        for _ in range(2):
            step = {x.id for n in step for x in ast.walk(defined[n])
                    if isinstance(x, ast.Name) and x.id in defined} - keep
            keep |= step
        nodes = sorted({id(defined[n]): defined[n] for n in keep}.values(), key=lambda n: n.lineno)
        chunk = [f"# {module}"]
        for node in nodes:
            seg = ast.get_source_segment(text, node) or ""
            if len(seg) > 1500:
                seg = seg[:1500].rstrip() + "\n    ..."
            chunk.append(seg)
        piece = "\n".join(chunk) + "\n"
        if used + len(piece) > limit:
            piece = piece[: max(0, limit - used)].rstrip() + "\n..."
        parts.append(piece)
        used += len(piece)
        if used >= limit:
            break
    return "\n".join(parts).strip()
