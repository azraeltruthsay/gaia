"""How CodeMind edits a file: she sizes the change, then picks the tool (nr5h).

Level 3 build practice (2026-12-15) gave her one tool, SEARCH/REPLACE, for
every job: 26 of 26 feature tasks failed, 16 with no usable patch at all
(quotes that weren't in the file, broken markers, blocks that changed
nothing). The way she handles a conversation is the model here: first gauge
what the turn needs, then use the tool that fits, with only what matters in
focus.

Her answer:

    SCOPE: change Bank.open, Bank.withdraw; add Bank.statement
    TOOL: functions
    ```python
    class Bank:
        def open(self, name, limit=0):
            ...
    ```

The tools:
- functions: whole functions and methods, put in by name with the parser.
  Nothing is quoted, so nothing has to match; what she doesn't write stays.
- patch: SEARCH/REPLACE blocks (codemind_patch), for a few lines in a long
  function.
- file: the complete new file.

CFR for code (code_view): a long file is shown with the functions in focus in
full and the rest folded to their first lines; naming one under SCOPE brings
it into focus on the next try. The functions tool works on a folded view
because it never quotes. Folding is done by the parser, never by a model.

Standard library only: practice loads it on the host.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set, Tuple

TOOLS = ("functions", "patch", "file")
CLOSE_LINE = "That's my thinking time. Now my answer: SCOPE, TOOL, then the edit:"
VIEW_LIMIT = 12000   # characters: a longer file is shown folded

_FENCE = re.compile(r"^```[a-zA-Z]*[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)
_SCOPE = re.compile(r"^\s*\**SCOPE\**\s*:\s*(.+)$", re.I | re.M)
_TOOL = re.compile(r"^\s*\**TOOL\**\s*:\s*\**\s*([a-zA-Z]+)", re.I | re.M)
_NAME = re.compile(r"[A-Za-z_][\w.]*")


def rules(folded: bool = False) -> str:
    """How to answer, as facts about the tools. `folded`: the code shown has
    folded parts."""
    return (
        "HOW TO ANSWER: first say what the change covers, then use the tool that fits it.\n"
        "SCOPE: change <the functions or methods that change>; add <the new ones>\n"
        "TOOL: functions, patch or file\n"
        "then the edit.\n\n"
        "The tools:\n"
        "- functions: each changed or new function written in full, in one ```python block. A method goes "
        "under its class line (`class Bank:` with only the methods you write). Each replaces the one with "
        "the same name, or is added when the name is new; imports and module-level names you write are "
        "added or replaced the same way. Nothing is quoted, so nothing has to match the file; what you "
        "don't write stays as it is.\n"
        "- patch: SEARCH/REPLACE blocks:\n"
        "<<<<<<< SEARCH\nlines copied exactly from the current code\n=======\nthe replacement lines\n"
        ">>>>>>> REPLACE\n"
        "  The SEARCH text must match the current code character for character, and only once. It suits a "
        "few lines inside a long function.\n"
        "- file: the complete new file, in one ```python block. It suits a small file where most of it changes.\n"
        + ("\nParts of the code are folded (\"... lines folded\"): they aren't shown. Name one under SCOPE "
           "and the next try shows it. A patch can't quote folded lines; functions and file can replace them.\n"
           if folded else "")
    )


# ── reading her answer ──────────────────────────────────────────────

@dataclass
class Scope:
    change: List[str] = field(default_factory=list)
    add: List[str] = field(default_factory=list)
    said: str = ""

    @property
    def names(self) -> Set[str]:
        return set(self.change) | set(self.add)


def read_scope(answer: str) -> Scope:
    """The SCOPE line(s): `change a, B.c; add d`. Lenient about wording."""
    scope = Scope()
    lines = _SCOPE.findall(answer or "")
    scope.said = " ".join(s.strip() for s in lines)[:400]
    for line in lines:
        part = "change"
        for piece in re.split(r"[;,]|\band\b", line):
            words = piece.strip().strip("*`").split()
            if not words:
                continue
            head = words[0].lower().rstrip(":")
            if head in ("change", "changes", "changed", "edit", "fix", "modify", "update"):
                part, words = "change", words[1:]
            elif head in ("add", "adds", "new", "added"):
                part, words = "add", words[1:]
            # "Balancer methods to support weights" is prose: in a phrase of
            # several words only the ones that look like code are names.
            prose = len(words) > 1
            for w in words:
                code_like = "(" in w or "`" in w
                w = w.strip("`*()[]:.,")
                if w.lower() in ("none", "nothing", "-", "the", "a", "method", "function", "methods",
                                 "functions", "class"):
                    continue
                if prose and not (code_like or looks_like_code(w)):
                    continue
                if _NAME.fullmatch(w):
                    w = w[:-2] if w.endswith("()") else w
                    (scope.change if part == "change" else scope.add).append(w)
    return scope


def looks_like_code(word: str) -> bool:
    """A dotted, underscored or capitalised name, not an English word."""
    return "." in word or "_" in word or any(c.isupper() for c in word)


def read_tool(answer: str, source: str) -> str:
    """The tool she named, or the one her answer is written in."""
    m = _TOOL.search(answer or "")
    if m and m.group(1).lower() in TOOLS:
        return m.group(1).lower()
    if "<<<<<<< SEARCH" in (answer or ""):
        return "patch"
    code = _code_block(answer)
    if code is not None and source.strip():
        try:
            mine, theirs = _top_names(ast.parse(code)), _top_names(ast.parse(source))
            if theirs and theirs <= mine:
                return "file"
        except (SyntaxError, ValueError):
            pass
    return "functions"


def _code_block(answer: str) -> Optional[str]:
    blocks = _FENCE.findall(answer or "")
    if not blocks and "```" in (answer or ""):   # opened and never closed
        blocks = [re.sub(r"^.*?```[a-zA-Z]*[ \t]*\n", "", answer, count=1, flags=re.S)]
    return max(blocks, key=len) if blocks else None


@dataclass
class Edit:
    tool: str
    code: Optional[str]          # the whole new file, or None
    why: str                     # why there is no code
    scope: Scope
    wrote: List[str] = field(default_factory=list)   # names the functions tool put in
    notes: List[str] = field(default_factory=list)   # facts about her scope


def read_answer(answer: str, source: str, fuzzy: bool = True) -> Edit:
    """Her answer applied to `source` with the tool she picked."""
    scope = read_scope(answer)
    tool = read_tool(answer, source)
    edit = Edit(tool, None, "", scope)
    if not (answer or "").strip():
        edit.why = "empty response"
        return edit
    if tool == "patch":
        from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks
        blocks, why = parse_patch_blocks(answer)
        code, why = (None, why) if why else apply_patch(source, blocks, fuzzy=fuzzy)
        edit.code, edit.why = code, (why or "")
    else:
        block = _code_block(answer)
        if block is None:
            edit.why = f"TOOL: {tool}, but there is no ```python block in the answer"
        elif tool == "file":
            try:
                ast.parse(block)
                edit.code = block.rstrip("\n") + "\n"
            except (SyntaxError, ValueError) as e:
                edit.why = f"it isn't valid Python: {e}"
        else:
            edit.code, edit.why, edit.wrote = apply_functions(source, block)
    if edit.code is not None and edit.code == source:
        edit.code, edit.why = None, "it changes nothing"
    edit.notes = scope_notes(scope, source)
    return edit


def scope_notes(scope: Scope, source: str) -> List[str]:
    """Facts about her scope against the file: a name to change that isn't
    there, a name to add that already is."""
    try:
        have = set(units(source))
    except (SyntaxError, ValueError):
        return []
    have_short = {n.rsplit(".", 1)[-1] for n in have}
    # A plain lowercase word missing from the file is more likely her prose
    # than a name; only code-looking names are worth a note.
    notes = [f"{n} is under change but isn't in the file" for n in scope.change
             if n not in have and n not in have_short and looks_like_code(n)]
    notes += [f"{n} is under add but is already in the file" for n in scope.add if n in have]
    return notes


# ── the functions tool ──────────────────────────────────────────────

def _start(node: ast.AST) -> int:
    decos = getattr(node, "decorator_list", None) or []
    return min([node.lineno] + [d.lineno for d in decos])


def _top_names(tree: ast.Module) -> Set[str]:
    out = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Assign):
            out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.add(n.target.id)
    return out


def _assigned(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _is_docstring(node: ast.AST) -> bool:
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str))


def _step(lines: List[str]) -> int:
    """The indent step of some code: the smallest indent of an indented line."""
    steps = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip() and ln.startswith(" ")]
    return min(steps) if steps else 4


def _segment(lines: List[str], node: ast.AST, indent: str, step: Tuple[int, int] = (4, 4)) -> List[str]:
    """The node's lines, moved to `indent`; `step` (hers, the file's) rescales
    her indent step to the file's."""
    seg = lines[_start(node) - 1:node.end_lineno]
    cut = node.col_offset
    mine, theirs = step
    out = []
    for ln in seg:
        body = ln[cut:] if ln[:cut].strip() == "" else ln.lstrip()
        if mine != theirs and body.startswith(" "):
            lead = len(body) - len(body.lstrip(" "))
            if lead % mine == 0:
                body = " " * (lead // mine * theirs) + body.lstrip(" ")
        out.append(indent + body if body.strip() else "")
    return out


def _class_line(node: ast.ClassDef) -> str:
    return " ".join([ast.unparse(d) for d in node.decorator_list]
                    + [ast.unparse(b) for b in node.bases] + [ast.unparse(k) for k in node.keywords])


def _body_indent(lines: List[str], cls: ast.ClassDef) -> str:
    first = cls.body[0]
    ln = lines[_start(first) - 1]
    return ln[:len(ln) - len(ln.lstrip())]


def apply_functions(source: str, code: str) -> Tuple[Optional[str], str, List[str]]:
    """(new file, why not, names put in). Each def/class/import/assignment in
    `code` replaces the one of the same name in `source` or is added."""
    try:
        mine = ast.parse(code)
    except (SyntaxError, ValueError) as e:
        return None, f"it isn't valid Python: {e}", []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as e:
        return None, f"the current file doesn't parse: {e}", []
    src, her = source.splitlines(), code.splitlines()
    step = (_step(her), _step(src))
    ops: List[Tuple[int, int, int, List[str]]] = []   # (start, end, order, new lines): lines[start:end] = new
    wrote: List[str] = []
    seq = 0

    def put(start: int, end: int, new: List[str]) -> None:
        nonlocal seq
        seq += 1
        ops.append((start, end, seq, new))

    top = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    top_assign = {_assigned(n): n for n in tree.body if _assigned(n)}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    have_imports = {ast.unparse(n) for n in imports}
    after_head = 0
    if tree.body and _is_docstring(tree.body[0]):
        after_head = tree.body[0].end_lineno
    if imports:
        after_head = max(after_head, max(n.end_lineno for n in imports))
    if tree.body and isinstance(tree.body[0], ast.ImportFrom) and tree.body[0].module == "__future__":
        after_head = max(after_head, tree.body[0].end_lineno)
    end = len(src)

    def place_new(i: int, new: List[str]) -> None:
        """A new top-level definition goes before the next one she wrote that
        the file has (her order: a base class before the class using it), or
        at the end."""
        for later in mine.body[i + 1:]:
            there = top.get(getattr(later, "name", "")) or top_assign.get(_assigned(later) or "")
            if there is not None:
                at = _start(there) - 1
                put(at, at, new + ["", ""])
                return
        put(end, end, ["", ""] + new)

    for i, node in enumerate(mine.body):
        if _is_docstring(node) or isinstance(node, ast.Pass):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if ast.unparse(node) not in have_imports:
                put(after_head, after_head, _segment(her, node, "", step))
            continue
        name = _assigned(node)
        if name:
            old = top_assign.get(name)
            new = _segment(her, node, "", step)
            if old is not None:
                put(_start(old) - 1, old.end_lineno, new)
            else:
                put(after_head, after_head, ([""] if after_head else []) + new)
            wrote.append(name)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            old = top.get(node.name)
            new = _segment(her, node, "", step)
            if old is not None and not isinstance(old, ast.ClassDef):
                put(_start(old) - 1, old.end_lineno, new)
            elif old is not None:
                return None, f"{node.name} is a class in the file, but you wrote it as a function", wrote
            else:
                place_new(i, new)
            wrote.append(node.name)
            continue
        if isinstance(node, ast.ClassDef):
            old = top.get(node.name)
            if old is None:
                place_new(i, _segment(her, node, "", step))
                wrote.append(node.name)
                continue
            if not isinstance(old, ast.ClassDef):
                return None, f"{node.name} is a function in the file, but you wrote it as a class", wrote
            # A bare `class Bank:` only says where the methods go; a class line
            # with bases or decorators that differ replaces the file's.
            if _class_line(node) and _class_line(node) != _class_line(old):
                if old.body[0].lineno == old.lineno or node.body[0].lineno == node.lineno:
                    return None, f"class {node.name}: its class line changed; use TOOL: file for that", wrote
                head = [ln[node.col_offset:] for ln in her[_start(node) - 1:node.body[0].lineno - 1]]
                head = [ln for ln in head if ln.strip() and not ln.strip().startswith("#")] or head
                put(_start(old) - 1, _start(old.body[0]) - 1 if not _is_docstring(old.body[0])
                    else old.body[0].lineno - 1, head)
                wrote.append(node.name)
            indent = _body_indent(src, old)
            methods = {m.name: m for m in old.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
            attrs = {_assigned(m): m for m in old.body if _assigned(m)}
            cls_head = old.body[0].end_lineno if _is_docstring(old.body[0]) else _start(old.body[0]) - 1
            if attrs:   # after the attributes it has: a dataclass's fields keep their order
                cls_head = max(m.end_lineno for m in attrs.values())
            for item in node.body:
                if _is_docstring(item) or isinstance(item, ast.Pass):
                    continue
                new = _segment(her, item, indent, step)
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    was = methods.get(item.name)
                    if was is not None:
                        put(_start(was) - 1, was.end_lineno, new)
                    else:
                        put(old.end_lineno, old.end_lineno, [""] + new)
                    wrote.append(f"{node.name}.{item.name}")
                elif _assigned(item):
                    was = attrs.get(_assigned(item))
                    if was is not None:
                        put(_start(was) - 1, was.end_lineno, new)
                    else:
                        put(cls_head, cls_head, new)
                    wrote.append(f"{node.name}.{_assigned(item)}")
                else:
                    return None, (f"class {node.name}: a statement other than a method or an attribute "
                                  f"(line {item.lineno}); use TOOL: file to change that"), wrote
            continue
        return None, (f"line {node.lineno}: a top-level statement other than a def, class, import or "
                      "assignment; use TOOL: file to change that"), wrote

    spans = sorted((s, e) for s, e, _, _ in ops if e > s)
    for (_, e1), (s2, _) in zip(spans, spans[1:]):
        if s2 < e1:
            return None, "two of the definitions you wrote replace the same lines", wrote
    out = list(src)
    # From the end up. At one line, a replacement goes first so that what is
    # put in before it lands in front; inserts keep the order she wrote them.
    for start, stop, _, new in sorted(ops, key=lambda o: (o[0], o[1] > o[0], o[2]), reverse=True):
        out[start:stop] = new
    result = "\n".join(out).rstrip("\n") + "\n"
    try:
        ast.parse(result)
    except (SyntaxError, ValueError) as e:
        return None, f"after putting your definitions in, the file isn't valid Python: {e}", wrote
    return result, "", wrote


# ── CFR for code: what she sees ─────────────────────────────────────

def units(source: str) -> dict:
    """name -> node for every top-level function and class and every method
    ("Class.method")."""
    out = {}
    for n in ast.parse(source).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[n.name] = n
        elif isinstance(n, ast.ClassDef):
            out[n.name] = n
            for m in n.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{n.name}.{m.name}"] = m
    return out


def _in_focus(name: str, focus: Set[str]) -> bool:
    short = name.rsplit(".", 1)[-1]
    cls = name.split(".", 1)[0] if "." in name else ""
    return name in focus or short in focus or (cls and cls in focus)


def code_view(source: str, focus: Iterable[str] = (), limit: int = VIEW_LIMIT) -> Tuple[str, bool]:
    """(what she is shown, folded or not). A file up to `limit` characters is
    shown whole. A longer one keeps the functions in `focus` (a name, a
    method's short name, or its class) in full; every other function's body
    is folded to its signature and docstring."""
    if len(source) <= limit:
        return source, False
    focus = {f for f in focus if f}
    try:
        found = units(source)
    except (SyntaxError, ValueError):
        return source, False
    lines = source.splitlines()
    folds = []
    for name, node in found.items():
        if isinstance(node, ast.ClassDef) or _in_focus(name, focus):
            continue
        body = node.body
        keep = body[0].end_lineno if _is_docstring(body[0]) else body[0].lineno - 1
        if keep >= node.end_lineno:
            continue
        first = lines[body[0].lineno - 1]
        ind = first[:len(first) - len(first.lstrip())]
        folds.append((keep, node.end_lineno, f"{ind}...  # {node.end_lineno - keep} lines folded: {name}"))
    if not folds:
        return source, False
    out = list(lines)
    for start, stop, line in sorted(folds, reverse=True):
        out[start:stop] = [line]
    return "\n".join(out) + "\n", True


def names_in(code: Optional[str]) -> Set[str]:
    """The function and method names a piece of code defines."""
    try:
        return set(units(code or ""))
    except (SyntaxError, ValueError):
        return set()


# ── what the failing tests run that she changed ─────────────────────

_FAILED = re.compile(r"^(?:FAILED|ERROR) \S*?::(\w+)", re.M)
_IN_FN = re.compile(r"^\S+\.py:\d+: in (\w+)", re.M)


def _called(test_src: str, tests: Set[str]) -> Set[str]:
    """Names the failing test functions call, following helpers in the same
    test module one level (make() in `b = make()`)."""
    try:
        tree = ast.parse(test_src or "")
    except SyntaxError:
        return set()
    fns = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    def names(fn) -> Set[str]:
        out = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                f = node.func
                out.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
            elif isinstance(node, ast.Attribute):      # b.statement passed around, not called
                out.add(node.attr)
        return out - {""}
    seen = set()
    for t in tests:
        if t in fns:
            seen |= names(fns[t])
    for helper in [h for h in seen if h in fns and not h.startswith("test")]:
        seen |= names(fns[helper])
    return seen


def _returns_value(fn: ast.AST) -> bool:
    """Whether the function itself (not a function inside it) returns a value."""
    stack = list(getattr(fn, "body", []))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Return) and node.value is not None:
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _raised(fn: ast.AST) -> Set[str]:
    out = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Raise) and node.exc is not None:
            e = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            out.add(e.attr if isinstance(e, ast.Attribute) else getattr(e, "id", ""))
    return out - {""}


def _params(fn: ast.AST) -> List[str]:
    a = fn.args
    return [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]


def facts_about(name: str, old: ast.AST, new: ast.AST) -> List[str]:
    """What a diff can hide: a return, a raise or a parameter that is gone."""
    out = []
    if _returns_value(old) and not _returns_value(new):
        out.append(f"{name}: the original returns a value; yours never returns one, so it gives None")
    for exc in sorted(_raised(old) - _raised(new)):
        out.append(f"{name}: the original raises {exc}; yours never does")
    gone = [p for p in _params(old) if p not in _params(new)]
    if gone:
        out.append(f"{name}: yours no longer takes {', '.join(gone)}")
    return out


def changed_under_test(original: str, new: str, report: str, test_src: str,
                       original_passed: bool = False, limit: int = 2500) -> str:
    """Facts for her next try: of what the failing tests run, the functions
    and methods her code changed, the likeliest first (named in the
    traceback, then raising or naming what the error names), each as a diff
    from the original, with what a diff can hide said in words. "" when
    there is nothing to show."""
    import difflib
    try:
        before, after = units(original), units(new)
    except (SyntaxError, ValueError):
        return ""
    report = report or ""
    tests = set(_FAILED.findall(report))
    in_trace = set(_IN_FN.findall(report))
    run = _called(test_src, tests) | in_trace
    errors = " ".join(ln for ln in report.splitlines() if ln.startswith("E "))
    error_words = set(re.findall(r"[A-Za-z_]\w+", errors))
    picked = []
    for name, node in after.items():
        old = before.get(name)
        if old is None or isinstance(node, ast.ClassDef) or ast.dump(old) == ast.dump(node):
            continue
        cls, _, short = name.rpartition(".")
        if short not in run and not (short == "__init__" and cls in run):   # Bank() runs Bank.__init__
            continue
        a = ast.get_source_segment(original, old) or ""
        b = ast.get_source_segment(new, node) or ""
        rank = (0 if short in in_trace else 1 if (_raised(old) | set(re.findall(r"\w+", a))) & error_words
                - {"self", "assert", "None", "in", "not"} and short != "__init__" else 2)
        diff = "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), f"{name}, before",
                                              f"{name}, yours", n=2, lineterm=""))
        picked.append((rank, len(diff), name, diff, facts_about(name, old, node)))
    if not picked:
        return ""
    picked.sort(key=lambda p: (p[0], p[1]))
    head = ("The original code passed these tests. Of what they run, your edit changed:"
            if original_passed else "Of what the failing tests run, your edit changed:")
    facts = [f for p in picked for f in p[4]]
    diffs, rest, used = [], [], 0
    for _, size, name, diff, _f in picked:
        if used + size <= limit or not diffs:
            diffs.append(diff if size <= limit else diff[:limit] + "\n... (cut)")
            used += min(size, limit)
        else:
            rest.append(name)
    text = head + ("\n" + "\n".join(f"- {f}" for f in facts) if facts else "")
    text += "\n```diff\n" + "\n".join(diffs) + "\n```"
    if rest:
        text += f"\nAlso changed, not shown: {', '.join(rest)}."
    return text
