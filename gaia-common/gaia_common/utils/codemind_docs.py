"""The documents about the code CodeMind is fixing, fetched for her (nr5h.1.1).

Practice (2026-12-21): with her documents only listed she read none in 50
tries, even when her thinking named the file that held the rule; with the
documents pasted beside the code she followed them on 39 of 42 details. So
CodeMind fetches them, chosen by code, not by a model (Prime declines to look;
Core agrees with whatever it is shown):

1. every section of a document the error names (by path or file name);
2. sections of the file's own service page that mention it;
3. design and founding documents that mention it (path, tail or module);
4. other services' generated pages that mention it;
5. sections that share two or more of the error's identifiers;

in that order, the best section of each document before a second one of any,
within a budget of tokens. The library is the one CFR
holds (cfr_library.library_files): founding documents, blueprints and the
generated pages, which the blueprint gate keeps true to the code.
"""
from __future__ import annotations

import re
from pathlib import Path

from gaia_common.utils.codemind_library import sections

DEFAULT_BUDGET = 3000            # tokens of documents in a fix prompt (CODEMIND.documents_budget)
CHARS_PER_TOKEN = 4
GENERIC = {"main.py", "__init__.py", "__main__.py", "config.py", "utils.py", "tools.py", "app.py", "server.py",
           "models.py", "types.py", "constants.py", "client.py", "core.py", "base.py", "routes.py", "cli.py"}
# Indexes that name every file: they say where things are, not how they work.
# FLAGS.md (s762): the flag ledger names every file that reads a flag; ~38 KB.
INDEXES = {"blueprints/generated/README.md", "blueprints/generated/REFERENCES.md", "blueprints/generated/FINDINGS.md",
           "blueprints/generated/FLAGS.md"}

# A document marked historical keeps its place in her library (CFR holds it,
# she can read it on purpose) but is never fetched into a fix: its paths and
# designs describe code that has since changed. The mark is its first line:
#   <!-- historical: why -->
HISTORICAL = re.compile(r"\A\s*<!--\s*historical\b[^>]*-->", re.I)


def historical(text: str) -> bool:
    return HISTORICAL.match(text) is not None


_IDENT = re.compile(r"\b(?:[A-Za-z]+_[A-Za-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)\b")


def library(knowledge: Path) -> dict:
    """{path relative to knowledge: text} of her documents that may be
    fetched (Markdown only: the JSON ones are data, not prose to read; not
    the index pages, not those marked historical)."""
    from gaia_common.utils.cfr_library import library_files
    out = {}
    for path in library_files(Path(knowledge)).values():
        if path.suffix == ".md" and str(path.relative_to(knowledge)) not in INDEXES:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if not historical(text):
                out[str(path.relative_to(knowledge))] = text
    return out


def file_names(file_path: str) -> list:
    """How documents name the file: its path inside its package, shorter
    tails of it, its file name and its dotted module, longest first."""
    rel = file_path.replace("\\", "/").split("/candidates/", 1)[-1]
    parts = [p for p in rel.split("/") if p]
    if parts[:1] == ["candidates"]:
        parts = parts[1:]
    pkg = next((i for i, p in enumerate(parts) if p.startswith("gaia_")), None)
    if pkg is not None:
        parts = parts[pkg:]
    names = ["/".join(parts[i:]) for i in range(len(parts))]
    if parts and parts[-1] in GENERIC:      # main.py alone names a file in every service
        names.pop()
    if pkg is not None and rel.endswith(".py"):
        dotted = ".".join(parts)[:-3]
        names += [dotted] + ([dotted.split(".", 1)[1]] if dotted.count(".") >= 2 else [])
    return sorted({n for n in names if n}, key=len, reverse=True)


def _pattern(name: str):
    return re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])")


def _mentions(text: str, name: str) -> bool:
    return _pattern(name).search(text) is not None


def service_of(file_path: str) -> str:
    """gaia-core for .../gaia-core/... or .../gaia_core/..., else ""."""
    m = re.search(r"(?:^|/)(gaia[-_][a-z]+)/", file_path.replace("\\", "/"))
    return m.group(1).replace("_", "-") if m else ""


def select(file_path: str, issue: str, docs: dict, budget: int = DEFAULT_BUDGET) -> list:
    """[(document, topic, text)] to paste, most relevant first, within budget
    tokens. Nothing when nothing in the library refers to this code."""
    names = file_names(file_path)
    patterns = [_pattern(n) for n in names]
    own = f"blueprints/generated/{service_of(file_path)}.md"
    named = {p for p in docs if _mentions(issue, p) or _mentions(issue, p.rsplit("/", 1)[-1])}
    idents = {w for w in _IDENT.findall(issue) if len(w) >= 4} - set(names)
    scored = []
    for order, (path, text) in enumerate(docs.items()):
        generated = path.startswith("blueprints/generated/")
        for i, (topic, body) in enumerate(sections(path, text)):
            hits = sum(len(p.findall(body)) for p in patterns)
            shared = sum(1 for w in idents if _mentions(body, w))
            if path in named:
                tier = 0                       # the error names it
            elif hits and path == own:
                tier = 1                       # the file's own service page
            elif hits and not generated:
                tier = 2                       # a design or founding document about it
            elif hits:
                tier = 3                       # another service's page: who calls it, what it calls
            elif shared >= 2:
                tier = 4                       # shares the error's identifiers
            else:
                continue
            scored.append((tier, -(min(hits, 3) + shared), order, i, path, topic, body))
    # The best section of each document before a second one of any: a table
    # that names the file on every row shouldn't crowd out the design that
    # explains it.
    ranked, seen = [], set()
    for row in sorted(scored):
        ranked.append((row[4] in seen, *row))
        seen.add(row[4])
    room, out = budget * CHARS_PER_TOKEN, []
    for *_, path, topic, body in sorted(ranked, key=lambda r: r[:5]):
        if len(body) <= room:
            out.append((path, topic, body))
            room -= len(body)
    return out


def render(chosen: list) -> str:
    """The block for the fix prompt, or "" when nothing was chosen."""
    if not chosen:
        return ""
    return ("GAIA DOCUMENTS ABOUT THIS CODE (sections of her library that refer to it; where a document "
            "and the code differ, the code is what runs):\n\n"
            + "\n".join(f"--- {path} ({topic}) ---\n{body.rstrip()}\n" for path, topic, body in chosen) + "\n")


def fetch(file_path: str, issue: str, knowledge: Path = Path("/knowledge"), budget: int = DEFAULT_BUDGET) -> str:
    """The documents block for a fix of file_path, or "" (budget 0, no
    library, nothing about this code)."""
    if budget <= 0 or not Path(knowledge).is_dir():
        return ""
    return render(select(file_path, issue, library(Path(knowledge)), budget))
