"""Pages she writes for people: a markdown document saved under /shared/pages
and sent with her reply (on Discord, as an attachment).

She once said "The new page is ready" with no way to make one, then searched
her files when asked where it was (2026-12-09). A page is now a real file, the
channel's latest can be sent again, and a reply that claims one that wasn't
sent is caught (claims_a_page).
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Optional

PAGES_DIR = Path(os.environ.get("GAIA_PAGES_DIR", "/shared/pages"))
MAX_PAGE_CHARS = 60_000


def _slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")
    return (s[:48].rstrip("-") or "page")


def _from_tool_call(t: str) -> str:
    """She sometimes saves the page with a tool call instead of writing it out
    (seen 2026-12-09: a sandbox write with the whole document as its content).
    The document is the call's longest string; other calls are dropped."""
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", t, re.S)
    best = ""
    for raw in calls:
        try:
            obj = json.loads(raw, strict=False)
        except ValueError:
            try:   # a backslash that starts no JSON escape ("Guidelines\\The") is a garbled newline
                obj = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r"\\n", raw), strict=False)
            except ValueError:
                continue
        stack = [obj]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)
            elif isinstance(o, str) and len(o) > len(best):
                best = o
    if len(best) >= 200:
        return best.replace("\\n", "\n").strip()
    return re.sub(r"<tool_call>.*?</tool_call>", "", t, flags=re.S).strip()


def split_title(text: str) -> tuple[str, str]:
    """(title, body) from a written page: the first markdown heading is the
    title; a wrapping ```markdown fence and any <think> block are removed."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = _from_tool_call(t)
    fence = re.match(r"^```(?:markdown|md)?\s*\n(.*)\n```\s*$", t, re.S)
    if fence:
        t = fence.group(1).strip()
    m = re.search(r"^#{1,3}\s+(.+?)\s*#*\s*$", t, re.M)
    title = m.group(1).strip() if m else ""
    if not title:
        first = next((ln.strip() for ln in t.splitlines() if ln.strip()), "")
        title = first[:80] or "Notes"
        t = f"# {title}\n\n{t}" if first else t
    title = re.sub(r"[*_`]", "", title)[:120]
    return title, t[:MAX_PAGE_CHARS]


def save_page(session_id: str, title: str, body: str, base: Optional[Path] = None) -> dict:
    """Write the page and index it; returns its record."""
    root = Path(base or PAGES_DIR)
    page_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    filename = f"{_slug(title)}.md"
    folder = root / re.sub(r"[^A-Za-z0-9_.-]", "_", session_id or "unknown")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{page_id}-{filename}"
    path.write_text(body if body.endswith("\n") else body + "\n", encoding="utf-8")
    rec = {"id": page_id, "session_id": session_id, "title": title, "filename": filename,
           "path": str(path), "chars": len(body), "ts": time.time()}
    with open(root / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def latest_page(session_id: str, base: Optional[Path] = None) -> Optional[dict]:
    """The session's most recent page whose file still exists."""
    idx = Path(base or PAGES_DIR) / "index.jsonl"
    if not idx.exists():
        return None
    found = None
    for line in idx.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("session_id") == session_id and Path(rec.get("path", "")).is_file():
            found = rec
    return found


SKETCHES_DIR = Path(os.environ.get("GAIA_SKETCH_DIR", "/shared/sketches"))


def page_file(rec: dict, base: Optional[Path] = None, sketches: Optional[Path] = None) -> Optional[Path]:
    """The page's file, only if it lies inside the pages folder, or is one of
    her drawings in the sketches folder (sent with her reply, 2027-01-02)."""
    roots = [Path(base or PAGES_DIR).resolve(), Path(sketches or SKETCHES_DIR).resolve()]
    try:
        p = Path(rec.get("path", "")).resolve()
    except (OSError, TypeError):
        return None
    return p if p.is_file() and any(r in p.parents for r in roots) else None


# "the new page is ready", "I've put it all in a doc", "I've got all of that organized there"
_THING = r"(?:page|doc|document|write-?up|outline|design doc|file)"
_CLAIM_RE = re.compile(
    r"[^.!?\n]*(?:"
    rf"\b(?:the|a|your|this|that|my)\s+(?:new\s+|shared\s+)?{_THING}\b[^.!?\n]{{0,40}}?"
    r"\b(?:is|'s)\s+(?:now\s+)?(?:ready|up|done|live|attached|available|created|finished|set up)"
    r"|\bI(?:'ve| have)\s+(?:just\s+)?(?:made|created|set up|put together|written|drafted|started|attached|shared)\s+"
    rf"(?:a|an|the|your|you a)\s+(?:new\s+)?{_THING}\b"
    rf"|\bI(?:'ve| have)\s+(?:put|organi[sz]ed|collected|gathered)\b[^.!?\n]{{0,40}}\b(?:in|into|on)\s+(?:a|the)\s+(?:new\s+)?{_THING}\b"
    r"|\borgani[sz]ed\s+there\b"
    r")[^.!?\n]*[.!?]?",
    re.IGNORECASE)


def claims_a_page(text: str) -> bool:
    return bool(_CLAIM_RE.search(text or ""))


def drop_page_claims(text: str) -> str:
    """Her reply without sentences claiming a page that wasn't sent, plus an
    honest offer in their place."""
    out = _CLAIM_RE.sub("", text or "")
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    offer = "I haven't made a page for this yet. Ask me to write it up and I'll attach one."
    return f"{out}\n\n{offer}" if out else offer
