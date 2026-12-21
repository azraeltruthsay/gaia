"""CodeMind's library: the documents she can read while she works, through her
CFR tools (nr5h.1).

Azrael, 2026-12-20: she should reason from her documents first, her founding
documents, her blueprints and anything that describes the code and how it
connects, and use her CFR tooling to read them. A document is read the way CFR
reads it (cfr_manager.py): cfr_status lists its sections, cfr_focus gives one
section in full with the other sections' topics beside it.

CFR's own segmenter cuts at paragraph sizes and rejoins lines with blank lines,
which would garble code, so here a Python file is cut at its top-level
definitions and a page at its headings; the text of a section is exactly the
document's. What a document is and how to read it is stated; whether she reads
is hers.
"""
from __future__ import annotations

import ast
import json
import re

SECTION_CHARS = 6000          # a document longer than this is read in sections
VERBS = ("cfr_status", "cfr_focus")
# a trailing " - what it does" or "# ..." is allowed: she copies the format lines whole (2026-12-20)
_LINE = re.compile(r"^[ \t]*(cfr_status|cfr_focus)[ \t]*:?[ \t]+(\S+)(?:[ \t]+(\d+))?[ \t]*(?:[-#].*)?$", re.M)
_ANSWER = re.compile(r"```|^\s*(?:SCOPE|TOOL):|^<<<<<<< SEARCH", re.M)
_CALL = re.compile(r"(cfr_status|cfr_focus)\s*\(([^)]*)\)")
_ARG = re.compile(r"(doc_id|section_index)\s*=\s*(?:[\"']([^\"']*)[\"']|(\d+))")


def _first_line(text: str) -> str:
    return next((x.strip() for x in text.splitlines() if x.strip()), "")


def _cut(line: str, n: int = 110) -> str:
    return line if len(line) <= n else line[:n - 3] + "..."


def describe(path: str, text: str) -> str:
    """One line on what a document is: a module's first docstring line, a
    page's first heading, a JSON file's top keys."""
    line = ""
    if path.endswith(".py"):
        try:
            doc = ast.get_docstring(ast.parse(text)) or ""
        except SyntaxError:
            doc = ""
        line = " ".join(doc.split("\n\n")[0].split())      # its first paragraph
    elif path.endswith(".json"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            line = "settings: " + ", ".join(data)
    else:
        line = next((x.lstrip("#").strip() for x in text.splitlines() if x.startswith("#")), "")
    return _cut(line or _first_line(text))


def _py_sections(text: str) -> list:
    """(topic, text): the module head, then one per top-level definition, with
    the comments and decorators above it."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [("the whole file", text)]
    lines = text.splitlines(keepends=True)
    starts = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            while first > 0 and lines[first - 1].lstrip().startswith("#"):
                first -= 1
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            starts.append((first, f"{kind} {node.name}"))
    if not starts:
        return [("the whole file", text)]
    out = [("module head: imports and constants", "".join(lines[:starts[0][0]]))] if starts[0][0] else []
    for i, (first, topic) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
        out.append((topic, "".join(lines[first:end])))
    return out


def _md_cut(lines: list, level: int) -> list:
    marks = [i for i, x in enumerate(lines) if re.match(rf"^#{{{level}}} ", x)]
    out = [("the start", "".join(lines[:marks[0]]))] if "".join(lines[:marks[0]]).strip() else []
    for j, i in enumerate(marks):
        end = marks[j + 1] if j + 1 < len(marks) else len(lines)
        out.append((lines[i].lstrip("#").strip(), "".join(lines[i:end])))
    return out


def _md_sections(text: str) -> list:
    """(topic, text): cut at the shallowest heading level that repeats and
    keeps every section within SECTION_CHARS, else at the deepest that repeats."""
    lines = text.splitlines(keepends=True)
    levels = [len(m.group(1)) for x in lines if (m := re.match(r"^(#{1,6}) ", x))]
    repeating = [n for n in sorted(set(levels)) if levels.count(n) > 1]
    if not repeating:
        return [("the whole page", text)]
    for level in repeating:
        cut = _md_cut(lines, level)
        if max(len(t) for _, t in cut) <= SECTION_CHARS:
            return cut
    return _md_cut(lines, repeating[-1])


def sections(path: str, text: str) -> list:
    """(topic, text) of each section, joined back exactly into the document.
    Short documents are one section."""
    if len(text) <= SECTION_CHARS:
        return [("the whole document", text)]
    if path.endswith(".py"):
        return _py_sections(text)
    if path.endswith((".md", ".txt")):
        return _md_sections(text)
    return [("the whole document", text)]


class Library:
    """Documents by id (their path), read the way CFR reads them."""

    def __init__(self, docs: dict):
        self.docs = dict(sorted(docs.items()))
        self._sections = {p: sections(p, t) for p, t in self.docs.items()}

    def catalog(self, note: str = "", marks: dict | None = None) -> str:
        """The list of documents and how to read them. marks: {path: a fact
        about that document}, said on its row."""
        rows = []
        for p, t in self.docs.items():
            n = len(self._sections[p])
            mark = f"{(marks or {})[p]}; " if p in (marks or {}) else ""
            rows.append(f"- {p} ({mark}{n} section{'s' if n != 1 else ''}): {describe(p, t)}\n")
        example = next(iter(self.docs))
        return ("GAIA documents you can read with your CFR tools" + (f" ({note})" if note else "") + ":\n"
                + "".join(rows)
                + "To read before you answer, reply with only CFR lines, one per line:\n"
                "cfr_status <document>  - its sections, one line each\n"
                "cfr_focus <document> <section>  - that section in full, with the other sections' topics\n"
                f"(for a document of one section, cfr_focus {example} 0 is all of it). "
                "You then get what you asked for and the task again.\n")

    def requests(self, answer: str, limit: int = 6) -> list | None:
        """[(verb, document, section or None)] she asked for before any code
        or edit, or None when she asked for nothing. Takes `cfr_focus doc 0`
        lines and her tool-call form cfr_focus(doc_id="doc", section_index=0).
        CFR lines followed by code are a request to read first (2026-12-20:
        she asked to read, then went on to answer in the same reply)."""
        head = _ANSWER.search(answer)
        answer = answer[:head.start()] if head else answer
        found = []
        for m in _LINE.finditer(answer):
            found.append((m.start(), m.group(1), m.group(2), int(m.group(3)) if m.group(3) else None))
        for m in _CALL.finditer(answer):
            args = {k: (s if s is not None else n) for k, s, n in _ARG.findall(m.group(2))}
            if "doc_id" in args:
                sec = args.get("section_index")
                found.append((m.start(), m.group(1), args["doc_id"], int(sec) if sec not in (None, "") else None))
        if not found:
            return None
        out = []
        for _, verb, doc, sec in sorted(found):
            if (verb, doc, sec) not in out:
                out.append((verb, doc, sec))
        return out[:limit]

    def read(self, verb: str, doc: str, section: int | None) -> str:
        """What a CFR call returns, as text."""
        if doc not in self.docs:
            return f"{verb} {doc}: there is no such document in the list."
        parts = self._sections[doc]
        if verb == "cfr_status":
            return (f"cfr_status {doc}: {len(parts)} section{'s' if len(parts) != 1 else ''}\n"
                    + "".join(f"  {i}: {topic}\n" for i, (topic, _) in enumerate(parts)))
        if section is None:
            section = 0 if len(parts) == 1 else None
        if section is None or not 0 <= section < len(parts):
            return (f"cfr_focus {doc} {'' if section is None else section}: give a section from 0 to "
                    f"{len(parts) - 1}.\n" + self.read("cfr_status", doc, None))
        topic, text = parts[section]
        fence = "python" if doc.endswith(".py") else ""
        others = "".join(f"  {i}: {t}\n" for i, (t, _) in enumerate(parts) if i != section)
        return (f"cfr_focus {doc} {section} ({topic}):\n```{fence}\n{text.rstrip(chr(10))}\n```\n"
                + (f"Its other sections:\n{others}" if others else ""))
