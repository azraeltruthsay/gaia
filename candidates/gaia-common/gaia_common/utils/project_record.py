"""A project's record: what's decided, what's open, what's on the table (2fmh).

A long brainstorm outgrows any window: a decision made two hours ago ("we're
using Godot") was gone from her prompt, and she cited Unity; with nothing
saying what the game is, she cast herself as its protagonist. A project
record is the standing answer, shown to her on every turn in the project's
channels:

  decided    what the people settled (only a person's words decide)
  question   open questions
  idea       ideas on the table, with who brought them
  dropped    set aside (kept, not shown)

Local only: /knowledge/projects/<name>/ (project.json: title, about,
channels; record.json: items). Never in the repo: it holds people's ideas.
Items are added by code (project_notes, from the conversation, each with the
words it came from) or by hand.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("GAIA.ProjectRecord")

KINDS = ("decided", "question", "idea")
STATUSES = ("open", "answered", "dropped")
_lock = threading.Lock()
_SHOW_IDEAS = 15
_SHOW_QUESTIONS = 8
_SIMILAR = 0.6


def root() -> Path:
    return Path(os.environ.get("PROJECTS_DIR") or
                Path(os.environ.get("KNOWLEDGE_DIR", "/knowledge")) / "projects")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def projects() -> Dict[str, dict]:
    out = {}
    base = root()
    if base.is_dir():
        for d in sorted(base.iterdir()):
            meta = _read(d / "project.json", None)
            if isinstance(meta, dict):
                out[d.name] = meta
    return out


def project_for_session(session_id: str) -> Optional[str]:
    """The project whose channel this session is, if any."""
    if not session_id:
        return None
    return next((name for name, meta in projects().items()
                 if session_id in (meta.get("channels") or [])), None)


def items(name: str) -> List[dict]:
    return list(_read(root() / name / "record.json", {"items": []}).get("items") or [])


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) > 2}


def _similar(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and len(ta & tb) / min(len(ta), len(tb)) >= _SIMILAR


def add(name: str, kind: str, text: str, by: str = "", quote: str = "", at: str = "",
        repeat_of: str = "") -> Optional[dict]:
    """Add an item; a near-repeat of an open item of the same kind is noted on
    it instead (count). repeat_of names an item already judged the same idea in
    other words (project_notes.find_repeat). Returns the item, or None if refused."""
    kind = (kind or "").strip().lower()
    text = (text or "").strip()
    if kind not in KINDS or not text:
        return None
    with _lock:
        path = root() / name / "record.json"
        rec = _read(path, {"items": []})
        its = rec.setdefault("items", [])
        for it in its:
            if it.get("kind") == kind and it.get("status") != "dropped" and (
                    it.get("id") == repeat_of or _similar(it.get("text", ""), text)):
                it["count"] = int(it.get("count") or 1) + 1
                if by and by not in (it.get("also_by") or []) and by != it.get("by"):
                    it.setdefault("also_by", []).append(by)
                _write(path, rec)
                return it
        if kind == "decided":
            # What it settles is no longer open.
            for it in its:
                if (it.get("kind") in ("idea", "question") and it.get("status") == "open"
                        and _similar(it.get("text", ""), text)):
                    it["status"], it["note"] = "answered", f"decided: {text[:200]}"
        item = {"id": f"p{len(its) + 1}", "kind": kind, "text": text[:300], "by": by[:60],
                "quote": quote[:400], "at": at or _now(), "status": "open", "count": 1}
        its.append(item)
        _write(path, rec)
        return item


def set_status(name: str, item_id: str, status: str, note: str = "") -> bool:
    if status not in STATUSES:
        return False
    with _lock:
        path = root() / name / "record.json"
        rec = _read(path, {"items": []})
        for it in rec.get("items") or []:
            if it.get("id") == item_id:
                it["status"] = status
                if note:
                    it["note"] = note[:300]
                _write(path, rec)
                return True
    return False


def block(name: str, with_ids: bool = False, every_idea: bool = False) -> str:
    """The record as declarative lines for her prompt ("" if nothing). With
    ids and every idea for the notes pass, which can drop or answer them."""
    meta = projects().get(name) or {}
    its = [i for i in items(name) if i.get("status") != "dropped"]
    decided = [i for i in its if i["kind"] == "decided"]
    questions = [i for i in its if i["kind"] == "question" and i.get("status") == "open"]
    ideas = [i for i in its if i["kind"] == "idea"]
    if not (meta.get("about") or decided or questions or ideas):
        return ""

    def who(i):
        names = [n for n in [i.get("by")] + list(i.get("also_by") or []) if n]
        return (f" ({', '.join(names)})" if names else "") + (f" [{i['id']}]" if with_ids else "")

    lines = [f"[Project: {meta.get('title') or name}]"]
    if meta.get("about"):
        lines.append(meta["about"])
    if decided:
        lines.append("Decided:")
        lines += [f"- {i['text']}{who(i)}" for i in decided]
    if questions:
        lines.append("Open questions:")
        lines += [f"- {i['text']}{who(i)}" for i in questions[-_SHOW_QUESTIONS:]]
    if ideas:
        # The most raised first, then the newest.
        limit = len(ideas) if every_idea else _SHOW_IDEAS
        shown = sorted(ideas, key=lambda i: (i.get("count") or 1, i.get("at") or ""), reverse=True)
        shown = sorted(shown[:limit], key=lambda i: i.get("at") or "")
        lines.append(f"Ideas on the table ({len(ideas)}; the most raised shown):"
                     if len(ideas) > limit else "Ideas on the table:")
        lines += [f"- {i['text']}{who(i)}" for i in shown]
    return "\n".join(lines)
