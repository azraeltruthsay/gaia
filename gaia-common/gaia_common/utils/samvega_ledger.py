"""Samvega as a ledger of mistakes (aidw.5, GROUNDED_SPEECH.md part C2).

Samvega artifacts were a pile: 2,224 of them by 2026-11-21, 2,221 marked
"reviewed" by a weight bump, none ever acted on. Here each one has an id
and a status, tracked the way beads track our work:

  open → amended → investigating → fixed → verified
       ↘ dismissed (with a reason)
  noted   — a finding nothing confirmed (judgment, unverified): kept, not acted on
  legacy  — written before the ledger (no status field); read as such, never rewritten

Who sets what:
  open / noted   the code that writes the finding (cross_tier_audit)
  amended        C3, after she corrects the message in place
  investigating, fixed, dismissed
                 her, through samvega(action=status)
  verified       only code (C4's replay of the original question); the
                 tool refuses it

The artifact files stay where they are (/knowledge/samvega/samvega_*.json)
and the fields are additive, so the sleep-cycle introspection and KV fold,
which read and rewrite whole files, keep working.

gjuh.10 adds what beads do with repeats:
  - the auditors that write prose of their own (confidence_mismatch,
    consistency_violation, user_correction) write "noted", and a repeat of
    a finding from the last two weeks (same trigger, same opening words) is
    counted on the one already there instead of written again;
  - patterns(): findings grouped by that signature, with counts, across the
    archive too (the parent view); samvega(list, status=patterns);
  - ready(): active findings not waiting on an open issue, heaviest first;
    samvega(list, status=ready).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("GAIA.SamvegaLedger")

STATUSES = ("open", "amended", "investigating", "fixed", "verified", "dismissed", "noted", "legacy")
ACTIVE = ("open", "amended", "investigating")
# Transitions she may make with the tool. verified is code's alone.
_HER_MOVES = {
    "open": {"investigating", "fixed", "dismissed"},
    "amended": {"investigating", "fixed", "dismissed"},
    "investigating": {"fixed", "dismissed", "open"},
    "fixed": {"investigating"},
    "noted": {"open", "dismissed"},
    "legacy": {"open", "dismissed"},
    "dismissed": {"open"},
    "verified": set(),
}


def samvega_dir() -> Path:
    return Path(os.environ.get("SAMVEGA_DIR") or
                Path(os.environ.get("KNOWLEDGE_DIR", "/knowledge")) / "samvega")


def short_id(stem: str) -> str:
    """'samvega_20261121_211651196478' -> 'sv-1a2b3c4d' (stable)."""
    return "sv-" + hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _status_of(d: dict) -> str:
    return d.get("status") or "legacy"


def _files(include_archive: bool = False) -> Iterable[Path]:
    root = samvega_dir()
    if root.exists():
        yield from sorted(root.glob("samvega_*.json"), reverse=True)
        if include_archive and (root / "archive").exists():
            yield from sorted((root / "archive").glob("samvega_*.json"), reverse=True)


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(p: Path, d: dict) -> None:
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def find(ref: str) -> Optional[Tuple[Path, dict]]:
    """A finding by short id (sv-…) or file stem."""
    ref = (ref or "").strip()
    if not ref:
        return None
    for p in _files(include_archive=True):
        if p.stem == ref or short_id(p.stem) == ref or p.name == ref:
            d = _load(p)
            if d is not None:
                return p, d
    return None


def summary(p: Path, d: dict, full: bool = False) -> dict:
    """A finding as she reads it."""
    out = {
        "id": short_id(p.stem),
        "status": _status_of(d),
        "when": (d.get("timestamp") or "")[:16].replace("T", " "),
        "where": (d.get("message_ref") or {}).get("where") or _where(d.get("session_id", "")),
        "claim": d.get("claim") or "",
        # A confirmed finding is what she said against what the source shows;
        # the old auditor's prose (what_went_wrong) only when there's nothing better.
        "what_went_wrong": _grounded_line(d) or (d.get("what_went_wrong") or "")[:300],
        "grounding": d.get("grounding") or "",
        "weight": d.get("weight", 0),
    }
    if d.get("issue_id"):
        out["issue_id"] = d["issue_id"]
    if count_of(d) > 1:
        out["count"] = count_of(d)
        out["last_seen"] = (d.get("last_seen") or "")[:16].replace("T", " ")
    if full:
        out.update({
            "you_said": (d.get("original_output_summary") or "")[:800],
            "evidence": (d.get("evidence") or "")[:1500],
            "checked_with": d.get("grounding_call") or "",
            "findings": d.get("findings") or [],
            "message_ref": d.get("message_ref") or {},
            "history": d.get("history") or [],
            "trigger": d.get("trigger") or "",
            "question": d.get("question") or "",
            "turn_looked_up": d.get("turn_looked_up"),
        })
    return out


def _grounded_line(d: dict) -> str:
    if d.get("grounding") != "confirmed" or not d.get("claim"):
        return ""
    src = d.get("grounding_call") or "the evidence"
    shows = re.sub(r"\s+", " ", d.get("evidence") or "").strip()[:300]
    return f'You said: "{d["claim"][:200]}". {src} shows: {shows}' if shows else \
        f'You said: "{d["claim"][:200]}", which {src} does not hold.'


def _where(session_id: str) -> str:
    s = session_id or ""
    if s.startswith("discord_dm_"):
        return "a Discord DM"
    if s.startswith("discord_channel_") or s.startswith("discord_"):
        return "a Discord channel"
    if s.startswith("web_"):
        return "the web chat"
    return s or "unknown"


def message_ref(session_id: str, said: str, sent_at: str = "") -> dict:
    """Where the mistaken message is, enough for C3 to find and edit it:
    platform, channel or user, when, and its opening words."""
    s = session_id or ""
    ref = {"session_id": s, "sent_at": sent_at or _now(), "said": (said or "")[:300], "where": _where(s)}
    m = re.match(r"discord_dm_(\d+)$", s)
    if m:
        ref.update(platform="discord", user_id=m.group(1))
    else:
        m = re.match(r"discord_(?:channel_)?(\d+)$", s)
        if m:
            ref.update(platform="discord", channel_id=m.group(1))
        elif s.startswith("web_"):
            ref.update(platform="web")
    return ref


def initial_fields(grounding: str, session_id: str = "", said: str = "") -> dict:
    """Ledger fields for a new finding: open when evidence confirmed it,
    noted otherwise."""
    status = "open" if grounding == "confirmed" else "noted"
    return {"status": status, "issue_id": "",
            "message_ref": message_ref(session_id, said) if session_id else {},
            "history": [{"at": _now(), "status": status, "by": "audit",
                         "note": "confirmed against evidence" if status == "open" else "not confirmed"}]}


def stamp(path, fields: dict) -> bool:
    """Merge fields into a finding written a moment ago (by path)."""
    try:
        p = Path(path)
        d = _load(p)
        if d is None:
            return False
        for k, v in fields.items():
            if k == "history" and d.get("history"):
                d["history"] = list(d["history"]) + list(v)
            else:
                d[k] = v
        _write(p, d)
        return True
    except Exception:
        logger.debug("Samvega stamp failed for %s", path, exc_info=True)
        return False


def list_findings(status: str = "active", limit: int = 10, include_archive: bool = False) -> dict:
    """Findings by status ("active" = open/amended/investigating; "all"),
    newest first, with counts of every status."""
    if status == "ready":
        return ready(limit)
    if status in ("patterns", "pattern"):
        return patterns(limit=limit)
    want = ACTIVE if status in ("", "active") else None if status == "all" else (status,)
    counts: Dict[str, int] = {}
    rows = []
    for p in _files(include_archive):
        d = _load(p)
        if d is None:
            continue
        st = _status_of(d)
        counts[st] = counts.get(st, 0) + 1
        if (want is None or st in want) and len(rows) < limit:
            rows.append(summary(p, d))
    return {"ok": True, "status": status or "active", "counts": counts, "findings": rows,
            "summary": f"{sum(counts.get(s, 0) for s in ACTIVE)} active "
                       f"({', '.join(f'{counts.get(s, 0)} {s}' for s in ACTIVE)}); "
                       f"{counts.get('legacy', 0)} from before the ledger."}


def show(ref: str) -> dict:
    hit = find(ref)
    if not hit:
        return {"ok": False, "error": f"No finding '{ref}'."}
    return {"ok": True, **summary(*hit, full=True)}


def note(ref: str, text: str, by: str = "GAIA") -> dict:
    hit = find(ref)
    if not hit:
        return {"ok": False, "error": f"No finding '{ref}'."}
    if not (text or "").strip():
        return {"ok": False, "error": "A note needs text."}
    p, d = hit
    d.setdefault("history", []).append({"at": _now(), "status": _status_of(d), "by": by, "note": text[:1000]})
    _write(p, d)
    return {"ok": True, "id": short_id(p.stem), "status": _status_of(d)}


# ── Repeats and patterns (gjuh.10) ──────────────────────────────────────
# Auditors that write their own prose; cross_tier_audit's findings are
# quoted sentences in context ("Three."), never merged.
PROSE_TRIGGERS = ("confidence_mismatch", "consistency_violation", "user_correction")
MERGE_WINDOW_DAYS = 14
_MERGE_INTO = ("open", "amended", "investigating", "noted", "legacy", "dismissed")
_SIG_WORDS = 12
_MAX_OCCURRENCES = 50


def signature(d: dict) -> str:
    """trigger + the first words of what it says went wrong (or her claim),
    lowercased, punctuation and quote styles dropped."""
    text = (d.get("what_went_wrong") or d.get("claim") or "").lower().replace("\u2019", "'")
    words = re.sub(r"[^a-z0-9 ]+", " ", text).split()[:_SIG_WORDS]
    return f"{d.get('trigger') or ''}|{' '.join(words)}"


def count_of(d: dict) -> int:
    try:
        return max(1, int(d.get("count") or 1))
    except (TypeError, ValueError):
        return 1


def _stem_day(stem: str) -> str:
    m = re.match(r"samvega_(\d{8})", stem)
    return m.group(1) if m else ""


def merge_repeat(d: dict, now: Optional[datetime] = None) -> Optional[Path]:
    """If d repeats a finding from the last MERGE_WINDOW_DAYS (same
    signature, not fixed/verified: a repeat after a fix is news), count it
    there and return that path; None to write d as new. Prose triggers only."""
    if d.get("trigger") not in PROSE_TRIGGERS:
        return None
    sig = signature(d)
    if sig.endswith("|"):
        return None
    now = now or datetime.now(timezone.utc)
    floor = (now - timedelta(days=MERGE_WINDOW_DAYS)).strftime("%Y%m%d")
    for p in _files():
        day = _stem_day(p.stem)
        if day and day < floor:
            break  # newest first
        old = _load(p)
        if not old or _status_of(old) not in _MERGE_INTO or signature(old) != sig:
            continue
        occ = list(old.get("occurrences") or [])
        occ.append({"at": d.get("timestamp") or _now(), "session_id": d.get("session_id", ""),
                    "weight": d.get("weight", 0)})
        old["occurrences"] = occ[-_MAX_OCCURRENCES:]
        old["count"] = count_of(old) + 1
        old["last_seen"] = d.get("timestamp") or _now()
        try:
            old["weight"] = max(float(old.get("weight") or 0), float(d.get("weight") or 0))
        except (TypeError, ValueError):
            pass
        _write(p, old)
        return p
    return None


def prose_fields(d: dict) -> dict:
    """Ledger fields for a new prose-auditor finding: noted (nothing checked
    it against a source), with its signature and a count of one."""
    return {"status": "noted", "issue_id": "", "count": 1, "signature": signature(d),
            "history": [{"at": _now(), "status": "noted", "by": "audit",
                         "note": "the auditor's own reading; not checked against a source"}]}


def patterns(min_count: int = 2, limit: int = 20, include_archive: bool = True) -> dict:
    """Findings grouped by signature, biggest first: the parent view."""
    groups: Dict[str, dict] = {}
    for p in _files(include_archive):
        d = _load(p)
        if d is None:
            continue
        sig = d.get("signature") or signature(d)
        if sig.endswith("|"):
            continue
        g = groups.setdefault(sig, {"trigger": d.get("trigger") or "", "count": 0, "findings": 0,
                                    "statuses": {}, "first": "", "last": "", "ids": [],
                                    "says": (d.get("what_went_wrong") or d.get("claim") or "")[:200]})
        n = count_of(d)
        g["count"] += n
        g["findings"] += 1
        st = _status_of(d) + (" (archived)" if p.parent.name == "archive" else "")
        g["statuses"][st] = g["statuses"].get(st, 0) + 1
        ts = (d.get("timestamp") or "")[:10]
        last = (d.get("last_seen") or d.get("timestamp") or "")[:10]
        g["first"] = min(g["first"] or ts, ts) if ts else g["first"]
        g["last"] = max(g["last"], last)
        if len(g["ids"]) < 5:
            g["ids"].append(short_id(p.stem))
    rows = sorted((dict(g, signature=k) for k, g in groups.items() if g["count"] >= min_count),
                  key=lambda g: (-g["count"], g["last"]))
    return {"ok": True, "patterns": rows[:limit], "total_patterns": len(rows),
            "summary": f"{len(rows)} patterns seen at least {min_count} times; "
                       f"the largest: {rows[0]['count']}x." if rows else "No repeated findings."}


RELATED_SIMILARITY = 0.4


def _gist(d: dict) -> str:
    q = re.sub(r"^[^:\n]{1,64}:\s", "", d.get("question") or "", count=1)
    return f"{q} {d.get('claim') or d.get('what_went_wrong') or ''}"


def related(ref: str, include_archive: bool = True) -> List[str]:
    """Other findings (not dismissed) that look like the same mistake: the same
    signature, or a question and claim that share most of their words (yjng:
    an issue is for a pattern, not one wrong answer)."""
    hit = find(ref)
    if not hit:
        return []
    p0, d0 = hit
    from gaia_common.utils.issue_ledger import _similarity
    sig, gist = d0.get("signature") or signature(d0), _gist(d0)
    out = []
    for p in _files(include_archive):
        if p == p0:
            continue
        d = _load(p)
        if d is None or _status_of(d) == "dismissed":
            continue
        same = not sig.endswith("|") and (d.get("signature") or signature(d)) == sig
        if same or _similarity(gist, _gist(d)) >= RELATED_SIMILARITY:
            out.append(short_id(p.stem))
    return out


def linked(issue_id: str) -> List[Tuple[str, str]]:
    """(finding id, status) of every finding linked to an issue."""
    if not issue_id:
        return []
    return [(short_id(p.stem), _status_of(d)) for p in _files(include_archive=True)
            for d in [_load(p)] if d is not None and d.get("issue_id") == issue_id]


def _waiting_on_issue(d: dict, issues: Optional[Dict[str, dict]]) -> bool:
    iid = d.get("issue_id")
    if not iid or issues is None:
        return False
    issue = issues.get(iid)
    return bool(issue) and str(issue.get("status") or "open") not in ("closed", "resolved", "fixed", "done")


def ready(limit: int = 10) -> dict:
    """Active findings not waiting on an open issue, heaviest first
    (weight x how often it happened)."""
    try:
        from gaia_common.utils import issue_ledger
        issues = issue_ledger.issues()
    except Exception:  # noqa: BLE001 - no issue ledger: nothing is waiting
        issues = None
    rows, waiting = [], 0
    for p in _files():
        d = _load(p)
        if d is None or _status_of(d) not in ACTIVE:
            continue
        if _waiting_on_issue(d, issues):
            waiting += 1
            continue
        rows.append((float(d.get("weight") or 0) * count_of(d), p, d))
    rows.sort(key=lambda r: -r[0])
    out = [dict(summary(p, d), count=count_of(d)) for _, p, d in rows[:limit]]
    return {"ok": True, "status": "ready", "findings": out,
            "summary": f"{len(rows)} ready; {waiting} waiting on an open issue."}


def set_status(ref: str, status: str, reason: str = "", by: str = "GAIA",
               as_code: bool = False, **fields) -> dict:
    """Move a finding. She (as_code=False) may make the moves in _HER_MOVES;
    code may set any status. dismissed needs a reason; fixed needs a note of
    what changed."""
    status = (status or "").strip().lower()
    if status not in STATUSES or status == "legacy":
        return {"ok": False, "error": f"Status must be one of: {', '.join(s for s in STATUSES if s != 'legacy')}."}
    hit = find(ref)
    if not hit:
        return {"ok": False, "error": f"No finding '{ref}'."}
    p, d = hit
    cur = _status_of(d)
    if not as_code:
        if status == "verified":
            return {"ok": False, "error": "verified is set when replaying the original question no longer "
                                          "produces the mistake; mark it fixed and the check will follow."}
        if status not in _HER_MOVES.get(cur, set()):
            return {"ok": False, "error": f"Can't move a {cur} finding to {status}.",
                    "allowed": sorted(_HER_MOVES.get(cur, set()))}
        if status in ("dismissed", "fixed") and not (reason or "").strip():
            return {"ok": False, "error": f"Say why it is {status} (reason=...)."}
    d["status"] = status
    for k, v in fields.items():
        if k in ("issue_id", "message_ref", "amended_text") and v is not None:
            d[k] = v
    d.setdefault("history", []).append({"at": _now(), "status": status, "by": by, "note": (reason or "")[:1000]})
    _write(p, d)
    logger.info("Samvega %s: %s -> %s (%s)", short_id(p.stem), cur, status, by)
    return {"ok": True, "summary": f"{short_id(p.stem)} is now {status} (it was {cur}).",
            "id": short_id(p.stem), "status": status, "was": cur}
