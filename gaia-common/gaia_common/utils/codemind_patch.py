"""SEARCH/REPLACE patch format for CodeMind fixes (s4r2).

Whole-file regeneration by a small model is maximal output tokens and
every untouched line is a mangling opportunity. Patch-mode asks the
model for surgical blocks instead:

    <<<<<<< SEARCH
    exact lines from the current file
    =======
    replacement lines
    >>>>>>> REPLACE

Discipline (borrowed from the Engineer's Edit tool): the SEARCH text
must match the file EXACTLY and UNIQUELY. Ambiguity or a non-match is
an error, never a guess — the caller falls back to the legacy
whole-file prompt.

fuzzy=True (opt-in) recovers the near-misses a small model makes when
copying: the right lines at the wrong indentation (the most common miss
measured on Prime, 2026-12-11), or a line or two slightly off. A block is
placed only where it fits ONE location clearly better than any other;
the replacement is re-indented to the file's indentation there. Anything
less certain is still an error.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from dataclasses import dataclass
from typing import List, Optional, Tuple

_BLOCK_RE = re.compile(
    r"<{7} SEARCH\n(.*?)\n?={7}\n(.*?)\n?>{7} REPLACE",
    re.DOTALL,
)


@dataclass(frozen=True)
class PatchBlock:
    search: str
    replace: str


def parse_patch_blocks(text: str) -> Tuple[List[PatchBlock], Optional[str]]:
    """Extract SEARCH/REPLACE blocks from an LLM response.

    Returns (blocks, error). error is set when the response contains no
    well-formed blocks or contains marker lines outside any block
    (a sign the model mangled the grammar).
    """
    if not text or not text.strip():
        return [], "empty response"

    blocks = [PatchBlock(search=m.group(1), replace=m.group(2))
              for m in _BLOCK_RE.finditer(text)]
    if not blocks:
        return [], "no SEARCH/REPLACE blocks found in response"

    # Marker hygiene: any marker lines left over after removing the
    # well-formed blocks mean the grammar was mangled.
    stripped = _BLOCK_RE.sub("", text)
    for marker in ("<<<<<<<", "=======", ">>>>>>>"):
        if marker in stripped:
            return [], f"stray {marker!r} marker outside a well-formed block"

    for i, b in enumerate(blocks):
        if not b.search.strip():
            return [], f"block {i + 1}: empty SEARCH section"
        if b.search == b.replace:
            return [], f"block {i + 1}: SEARCH and REPLACE are identical"
    return blocks, None


FUZZY_MIN_RATIO = 0.9   # how alike a near-match must be
FUZZY_MARGIN = 0.05     # how much better than any other place it must fit


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _first_text(lines: List[str]) -> Optional[str]:
    return next((ln for ln in lines if ln.strip()), None)


def _reindent(lines: List[str], have: str, want: str) -> List[str]:
    """Shift lines by the difference between indentation `have` (the
    model's) and `want` (the file's), keeping their shape relative to each other."""
    shift = len(want) - len(have)
    if shift == 0:
        return lines
    out = []
    for ln in lines:
        if not ln.strip():
            out.append(ln)
        elif shift > 0:
            out.append(want[:shift] + ln)
        else:
            out.append(ln[min(-shift, len(_indent(ln))):])
    return out


def _locate(file_lines: List[str], search_lines: List[str]) -> Tuple[Optional[Tuple[int, int]], str]:
    """Where a SEARCH that isn't an exact copy belongs: (start, length) in
    file_lines, and how it was found; (None, reason) when no single place
    is clearly right."""
    n = len(search_lines)
    want = [ln.strip() for ln in search_lines]
    stripped = [ln.strip() for ln in file_lines]
    same = [i for i in range(len(file_lines) - n + 1) if stripped[i:i + n] == want]
    if len(same) == 1:
        return (same[0], n), "indentation"
    if len(same) > 1:
        return None, f"matches {len(same)} locations once indentation is ignored"
    target = "\n".join(want)
    scored = []
    for m in {max(1, n - 1), n, n + 1}:
        for i in range(len(file_lines) - m + 1):
            sm = SequenceMatcher(None, target, "\n".join(stripped[i:i + m]), autojunk=False)
            if sm.real_quick_ratio() < FUZZY_MIN_RATIO or sm.quick_ratio() < FUZZY_MIN_RATIO:
                continue
            scored.append((sm.ratio(), i, m))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < FUZZY_MIN_RATIO:
        return None, "no close match"
    best, start, length = scored[0]
    rivals = [r for r, i, m in scored[1:] if i + m <= start or i >= start + length]
    if rivals and rivals[0] > best - FUZZY_MARGIN:
        return None, "close to more than one location"
    return (start, length), f"near match ({best:.2f})"


def _apply_fuzzy(content: str, b: PatchBlock) -> Tuple[Optional[str], str]:
    file_lines = content.splitlines(keepends=True)
    search_lines = b.search.splitlines()
    where, how = _locate([ln.rstrip("\r\n") for ln in file_lines], search_lines)
    if where is None:
        return None, how
    start, length = where
    window = [ln.rstrip("\r\n") for ln in file_lines[start:start + length]]
    have, want = _first_text(search_lines), _first_text(window)
    replace = _reindent(b.replace.splitlines(), _indent(have or ""), _indent(want or ""))
    ends_nl = file_lines[start + length - 1].endswith("\n") if length else True
    new = [ln + "\n" for ln in replace]
    if new and not ends_nl:
        new[-1] = new[-1][:-1]
    return "".join(file_lines[:start] + new + file_lines[start + length:]), how


def _line_starts(content: str, search: str, anywhere: bool = False) -> List[int]:
    """Where `search` occurs starting at the beginning of a line (or
    anywhere, for a one-line edit within a line). A multi-line match that
    starts partway into a line is not a copy of those lines: a SEARCH
    indented 4 spaces is found inside a line indented 12, and replacing
    there leaves the 8 extra spaces before the first replacement line only
    (05ab27a, run 14: the patched file no longer imported)."""
    out, i = [], content.find(search)
    while i != -1:
        if anywhere or i == 0 or content[i - 1] == "\n":
            out.append(i)
        i = content.find(search, i + 1)
    return out


def apply_patch(original: str, blocks: List[PatchBlock], fuzzy: bool = False,
                notes: Optional[List[str]] = None) -> Tuple[Optional[str], Optional[str]]:
    """Apply blocks to original content. Returns (new_content, error).

    Each SEARCH must occur exactly once in the (progressively patched)
    content, starting at the beginning of a line. Zero matches or more than one match aborts the whole patch,
    unless fuzzy finds the one place a near-copy belongs (see the module
    docstring); each such placement is described in `notes`.
    """
    if not blocks:
        return None, "no blocks to apply"
    content = original
    for i, b in enumerate(blocks):
        inline = "\n" not in b.search and "\n" not in b.replace
        at = _line_starts(content, b.search, anywhere=inline)
        count = len(at)
        partial = count == 0 and b.search in content
        if count == 0 and fuzzy:
            placed, how = _apply_fuzzy(content, b)
            if placed is None:
                return None, f"block {i + 1}: SEARCH text not found in file ({how})"
            if notes is not None:
                notes.append(f"block {i + 1}: placed by {how}")
            content = placed
            continue
        if partial:
            return None, (f"block {i + 1}: SEARCH text matches only part of a line "
                          "(copy whole lines, with their indentation)")
        if count == 0:
            return None, f"block {i + 1}: SEARCH text not found in file"
        if count > 1:
            return None, f"block {i + 1}: SEARCH text matches {count} locations (must be unique)"
        content = content[:at[0]] + b.replace + content[at[0] + len(b.search):]
    if content == original:
        return None, "patch produced no change"
    return content, None
