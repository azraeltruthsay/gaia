"""GAIA's issue ledger: where she records the bugs she finds in herself (a0aw.1).

The Record step of the self-repair loop (knowledge/blueprints/SELF_REPAIR_LOOP.md).
Beads is the system of record, but the beads database lives on the host and no
container runs `bd`. So she writes here, an append-only JSONL of events in
/shared/issues/, and a host bridge (scripts/gaia_issue_bridge.py) turns each issue
into a bead labelled `gaia-found` and writes the bead id and status back to
beads.json, which she reads.

    ledger.jsonl  — hers. One event per line: file / note / status.
    beads.json    — the bridge's. {"issues": {gi-id: {"bead", "bead_status", ...}},
                    "ledger_offset": <events already mirrored>}

An issue needs evidence, and the evidence is checked (a0aw.6): every line
introspect shows her (turns, logs) is kept for two hours in shown.jsonl, and
an issue she files herself is refused unless at least one evidence line matches
something she was shown. The loop's first probe had her inventing a finding that
was in nothing she had been given. Each line's result is kept with the issue. Filing an issue that matches an open one returns
the open one instead of a duplicate (CodeMind once proposed the same false
positive 134 times).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def _non_operator(speaker) -> bool:
    """A turn's speaker (gaia-mcp's _speaker) who isn't Azrael. No speaker
    means her own background work."""
    return isinstance(speaker, dict) and not speaker.get("operator")


def _speaker_id(speaker) -> str:
    return str(speaker.get("id") or speaker.get("who") or "someone")[:80] if isinstance(speaker, dict) else ""

ISSUES_DIR = Path(os.environ.get("GAIA_ISSUES_DIR", "/shared/issues"))
LEDGER = "ledger.jsonl"
BEADS_MAP = "beads.json"
SHOWN = "shown.jsonl"
SHOWN_TTL_S = 2 * 3600
_SHOWN_MAX_LINES = 20000

STATUSES = ("open", "investigating", "proposed", "fixed", "wontfix")
MAX_NEW_PER_DAY = 10
DUPLICATE_SIMILARITY = 0.6
_MAX_FIELD = 2000
_MAX_EVIDENCE_LINES = 20

_WORD = re.compile(r"[a-z0-9_]+")
_STOP = frozenset("a an the and or of to in on for is was it she her i my me that this with as at by from be".split())


def _dir(base: Optional[Path] = None) -> Path:
    # read at call time: a test (or a caller) that sets GAIA_ISSUES_DIR after
    # import must not write into the live ledger
    return Path(base) if base else Path(os.environ.get("GAIA_ISSUES_DIR", str(ISSUES_DIR)))


def _clip(text, limit: int = _MAX_FIELD) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tokens(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _events(base: Optional[Path] = None) -> List[dict]:
    path = _dir(base) / LEDGER
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _append(event: dict, base: Optional[Path] = None) -> None:
    d = _dir(base)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def _norm(text) -> str:
    text = str(text).lower().strip().strip('"\'`').strip()
    return " ".join(text.split())


def record_shown(lines, base: Optional[Path] = None) -> None:
    """Remember what introspect showed her, so her evidence can be checked."""
    lines = [str(ln)[:600] for ln in (lines or []) if str(ln).strip()]
    if not lines:
        return
    d = _dir(base)
    try:
        d.mkdir(parents=True, exist_ok=True)
        path = d / SHOWN
        now = time.time()
        keep = []
        if path.is_file() and path.stat().st_size > 4 * 1024 * 1024:
            for raw in path.read_text(encoding="utf-8").splitlines():
                try:
                    if json.loads(raw).get("ts", 0) >= now - SHOWN_TTL_S:
                        keep.append(raw)
                except json.JSONDecodeError:
                    continue
            path.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": now, "lines": lines}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _shown_lines(base: Optional[Path] = None) -> List[str]:
    path = _dir(base) / SHOWN
    if not path.is_file():
        return []
    cutoff = time.time() - SHOWN_TTL_S
    out: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if entry.get("ts", 0) >= cutoff:
            out.extend(_norm(ln) for ln in entry.get("lines", []))
    return out[-_SHOWN_MAX_LINES:]


def verify_evidence(evidence: List[str], base: Optional[Path] = None) -> List[bool]:
    """For each evidence line: does it match something introspect showed her in
    the last two hours? A quote inside a shown line, a shown line inside the
    quote, or (for a paraphrased quote) 80% of its words in one shown line."""
    shown = _shown_lines(base)
    out = []
    for ev in evidence:
        e = _norm(ev)
        ok = False
        if len(e) >= 8 and shown:
            toks = _tokens(e)
            for line in shown:
                if e in line or (len(line) >= 20 and line in e):
                    ok = True
                    break
                if len(toks) >= 4 and len(toks & _tokens(line)) >= 0.8 * len(toks):
                    ok = True
                    break
        out.append(ok)
    return out


# gjuh: an issue filed by code from the outcome ledger (counted, not seen).
# Its evidence is ledger records, checked against the ledger itself.
OUTCOME_LEDGER_SOURCE = "outcome_ledger"
_RECORD_KEYS = ("ts", "kind", "packet_id", "tool", "action", "path", "gate", "ok", "error")


def outcome_evidence_line(rec: dict) -> str:
    """One ledger record as an evidence line: its identifying fields as JSON
    (no session id, no request text)."""
    d = {k: rec[k] for k in _RECORD_KEYS if k in rec}
    if isinstance(d.get("error"), str) and len(d["error"]) > 200:
        d["error"] = d["error"][:199] + "…"      # keeps the line under the evidence clip
    return json.dumps(d, ensure_ascii=False)


def _same(field: str, have, want) -> bool:
    if field == "error" and isinstance(want, str) and want.endswith("…"):
        return isinstance(have, str) and have.startswith(want[:-1])
    return have == want


def verify_outcome_evidence(evidence: List[str], ledger_path: Optional[str] = None) -> List[bool]:
    """For each line: is it a record that is in the outcome ledger, field for field?"""
    path = ledger_path or os.environ.get("OUTCOME_LEDGER_PATH", "/shared/outcomes/ledger.jsonl")
    want: Dict[tuple, dict] = {}
    for ev in evidence:
        try:
            d = json.loads(ev)
            want[(d["packet_id"], d["kind"], d["ts"])] = d
        except (ValueError, KeyError, TypeError):
            continue
    found = set()
    for p in (path + ".1", path):
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    key = (rec.get("packet_id"), rec.get("kind"), rec.get("ts"))
                    d = want.get(key)
                    if d is not None and all(_same(k, rec.get(k), v) for k, v in d.items()):
                        found.add(key)
        except OSError:
            continue
    out = []
    for ev in evidence:
        try:
            d = json.loads(ev)
            out.append((d["packet_id"], d["kind"], d["ts"]) in found)
        except (ValueError, KeyError, TypeError):
            out.append(False)
    return out


def _beads_map(base: Optional[Path] = None) -> dict:
    path = _dir(base) / BEADS_MAP
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def issues(base: Optional[Path] = None) -> Dict[str, dict]:
    """Fold the event log into the current state of each issue, joined with
    what the bridge knows (bead id, bead status)."""
    state: Dict[str, dict] = {}
    for ev in _events(base):
        iid = ev.get("id")
        kind = ev.get("event")
        if kind == "file" and iid:
            state[iid] = {
                "id": iid,
                "title": ev.get("title", ""),
                "symptom": ev.get("symptom", ""),
                "evidence": ev.get("evidence", []),
                "evidence_verified": ev.get("evidence_verified", []),
                "suspected_cause": ev.get("suspected_cause", ""),
                "playbook": ev.get("playbook", ""),
                "source": ev.get("source", ""),
                "status": "open",
                "filed": ev.get("ts"),
                "notes": [],
                "file": "",
                "original_prompt": ev.get("original_prompt", ""),
            }
        elif iid in state and kind == "note":
            state[iid]["notes"].append({"ts": ev.get("ts"), "text": ev.get("text", "")})
            if ev.get("file"):
                state[iid]["file"] = ev["file"]
        elif iid in state and kind == "status":
            if ev.get("file"):
                state[iid]["file"] = ev["file"]
            state[iid]["status"] = ev.get("status", state[iid]["status"])
            if ev.get("note"):
                state[iid]["notes"].append({"ts": ev.get("ts"), "text": f"[{ev['status']}] {ev['note']}"})
    bridged = _beads_map(base).get("issues", {})
    for iid, issue in state.items():
        b = bridged.get(iid) or {}
        issue["bead"] = b.get("bead")
        issue["bead_status"] = b.get("bead_status")
    return state


def _is_closed(issue: dict) -> bool:
    return issue["status"] in ("fixed", "wontfix") or issue.get("bead_status") == "closed"


def file_issue(title: str, symptom: str, evidence, suspected_cause: str = "",
               playbook: str = "", source: str = "self", base: Optional[Path] = None,
               original_prompt: str = "", evidence_checked: Optional[List[bool]] = None,
               speaker: Optional[dict] = None) -> dict:
    """Record a bug she found. `evidence` is the log lines or reply text she
    actually saw (a string or a list of lines); at least one is required.

    `evidence_checked` (yjng): code's own per-line check, for a caller that
    took the lines from a record rather than from her; not reachable from her
    issue tool.

    `original_prompt` (a0aw.3): the verbatim request that triggered this,
    when the caller can tie the finding to one specific turn — kept separate
    from `evidence` (which deliberately excludes bare "asked" text as fault
    evidence) so a later replay step can resend exactly what was asked.

    `speaker`: who asked for this, when a person did. An issue filed in a
    turn with someone other than Azrael is recorded as reported by a user
    (source "user"), whatever source the call named."""
    if _non_operator(speaker) and not str(source or "").lower().startswith("user"):
        source = "user"
    title = _clip(title, 120)
    symptom = _clip(symptom)
    if isinstance(evidence, str):
        evidence = [ln for ln in evidence.splitlines() if ln.strip()]
    if evidence_checked is not None and len(evidence_checked) != len(evidence or []):
        return {"ok": False, "error": "evidence_checked needs one mark per evidence line"}
    pairs = [(_clip(e, 500), bool(evidence_checked[i]) if evidence_checked is not None else None)
             for i, e in enumerate(evidence or []) if str(e).strip()][:_MAX_EVIDENCE_LINES]
    evidence = [e for e, _ in pairs]
    if not title or not symptom:
        return {"ok": False, "error": "title and symptom are required"}
    if not evidence:
        return {"ok": False, "error": "evidence is required: quote the log lines or reply text you saw "
                                      "(introspect logs first); an issue with no evidence is a guess"}

    if source == OUTCOME_LEDGER_SOURCE:
        # counted by code: every line must be a record in the outcome ledger
        verified = verify_outcome_evidence(evidence)
        if not all(verified):
            return {"ok": False, "error": "evidence lines that aren't outcome-ledger records"}
    elif evidence_checked is not None:
        # yjng: code checked each line itself (against the record it came
        # from); matching it against what it just showed her proves nothing.
        verified = [bool(m) for _, m in pairs]
    else:
        verified = verify_evidence(evidence, base)
    reported = (source or "").lower().startswith(("user", OUTCOME_LEDGER_SOURCE))
    if not reported and not any(verified):
        return {"ok": False, "error": "none of the evidence matches anything introspect showed you in the last "
                                      "two hours. Look first (introspect turns or logs), then quote the lines "
                                      "you saw. If a person reported this to you, file it with source 'user'."}

    current = issues(base)
    probe = f"{title} {symptom}"
    for issue in current.values():
        if _is_closed(issue):
            continue
        if _similarity(probe, f"{issue['title']} {issue['symptom']}") >= DUPLICATE_SIMILARITY:
            return {"ok": True, "duplicate": True, "id": issue["id"], "bead": issue.get("bead"),
                    "message": f"Already filed as {issue['id']} ('{issue['title']}'). "
                               "Add what you found as a note on it instead."}

    day_ago = time.time() - 86400
    recent = sum(1 for i in current.values() if (i.get("filed") or 0) >= day_ago)
    if recent >= MAX_NEW_PER_DAY:
        return {"ok": False, "error": f"{recent} issues filed in the last day (limit {MAX_NEW_PER_DAY}); "
                                      "add notes to open ones, or wait"}

    ts = time.time()
    iid = "gi-" + hashlib.sha1(f"{title}|{symptom}|{ts}".encode()).hexdigest()[:6]
    _append({"event": "file", "id": iid, "ts": ts, "title": title, "symptom": symptom,
             "evidence": evidence, "evidence_verified": verified, "suspected_cause": _clip(suspected_cause),
             "playbook": _clip(playbook, 80), "source": _clip(source, 40),
             "original_prompt": _clip(original_prompt, 4000),
             **({"speaker": _speaker_id(speaker)} if _non_operator(speaker) else {})}, base)
    unverified = len(verified) - sum(verified)
    note = f" {unverified} evidence line(s) did not match what you were shown and are marked unverified." if unverified else ""
    return {"ok": True, "id": iid, "evidence_verified": verified, "message": f"Filed {iid}.{note} It becomes a bead (label gaia-found) "
                                              "when the bridge next runs; `issues` shows its bead id."}


def note_issue(issue_id: str, text: str, base: Optional[Path] = None, file: str = "",
               speaker: Optional[dict] = None) -> dict:
    """Add what she learned. `file` names the file or function where she thinks
    the bug is (a0aw.7): an open issue that names one goes to CodeMind. Only
    she or Azrael can name it: in a turn with anyone else the note is kept
    and `file` is not."""
    text = _clip(text)
    file = _file_from(speaker, file, issue_id)
    if not text:
        return {"ok": False, "error": "text is required"}
    if issue_id not in issues(base):
        return {"ok": False, "error": f"no issue {issue_id}"}
    event = {"event": "note", "id": issue_id, "ts": time.time(), "text": text}
    if file:
        event["file"] = _clip(file, 300)
    if _non_operator(speaker):
        event["speaker"] = _speaker_id(speaker)
    _append(event, base)
    return {"ok": True, "id": issue_id}


def _file_from(speaker, file: str, issue_id: str) -> str:
    if file and _non_operator(speaker):
        logger.info("issue %s: file %r not set (named in a turn with %s)",
                    issue_id, str(file)[:120], _speaker_id(speaker))
        return ""
    return file


def set_status(issue_id: str, status: str, note: str = "", base: Optional[Path] = None,
               file: str = "", source: str = "", speaker: Optional[dict] = None) -> dict:
    """Move an issue along: investigating → proposed → fixed (or wontfix).
    'fixed' is her report; the bead stays open until the fix is promoted and
    someone who can promote closes it."""
    status = (status or "").strip().lower()
    if status not in STATUSES:
        return {"ok": False, "error": f"status must be one of {', '.join(STATUSES)}"}
    if issue_id not in issues(base):
        return {"ok": False, "error": f"no issue {issue_id}"}
    file = _file_from(speaker, file, issue_id)
    event = {"event": "status", "id": issue_id, "ts": time.time(), "status": status, "note": _clip(note)}
    if file:
        event["file"] = _clip(file, 300)
    if _non_operator(speaker):
        event["speaker"] = _speaker_id(speaker)
    if source:
        event["source"] = _clip(source, 40)
    _append(event, base)
    return {"ok": True, "id": issue_id, "status": status}


def list_issues(status: str = "", include_closed: bool = False, base: Optional[Path] = None) -> dict:
    out = []
    for issue in issues(base).values():
        if status and issue["status"] != status:
            continue
        if not status and not include_closed and _is_closed(issue):
            continue
        out.append({k: issue[k] for k in ("id", "title", "status", "bead", "bead_status", "playbook")}
                   | {"notes": len(issue["notes"])})
    out.sort(key=lambda i: i["id"])
    return {"ok": True, "count": len(out), "issues": out}


def get_issue(issue_id: str, base: Optional[Path] = None) -> dict:
    issue = issues(base).get(issue_id)
    if not issue:
        return {"ok": False, "error": f"no issue {issue_id}"}
    return {"ok": True, "issue": issue}


# ── The whole tracker, read-only ───────────────────────────────────────
# Azrael, 2026-11-24: she should see every bead, not only the ones she
# filed ("at some point she should be capable of taking the AI coding reins
# of this project"). The host bridge exports beads to tracker.jsonl each
# run; she reads it here. Writing to beads stays with the ledger + bridge.

TRACKER = "tracker.jsonl"
TRACKER_PREFIX = "GAIA_Project-"
_ACTIVE = ("open", "in_progress", "blocked")
_TRACKER_LIST_MAX = 40


def _tracker(base: Optional[Path] = None) -> tuple:
    path = _dir(base) / TRACKER
    rows: List[dict] = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        age_min = int((time.time() - path.stat().st_mtime) // 60)
    except OSError:
        return [], None
    return rows, age_min


def _bead_id(bead_id: str) -> str:
    bead_id = (bead_id or "").strip()
    return bead_id if bead_id.startswith(TRACKER_PREFIX) or not bead_id else TRACKER_PREFIX + bead_id


def _no_tracker() -> dict:
    return {"ok": False, "error": "the bead tracker hasn't been exported to me yet "
                                  "(the host bridge writes /shared/issues/tracker.jsonl)"}


def list_beads(status: str = "", query: str = "", limit: int = 20, base: Optional[Path] = None) -> dict:
    """Beads in the project tracker. No status: the active ones (open, in
    progress, blocked); status 'all' includes closed. `query` keeps beads
    whose title or description has all its words."""
    rows, age = _tracker(base)
    if age is None:
        return _no_tracker()
    status = (status or "").strip().lower()
    wanted = None if status == "all" else ({status} if status else set(_ACTIVE))
    words = _tokens(query or "")
    out = []
    for r in rows:
        if wanted is not None and r.get("status") not in wanted:
            continue
        if words and not words <= _tokens(f"{r.get('title', '')} {r.get('description', '')} {r.get('id', '')}"):
            continue
        out.append(r)
    # Highest priority first; within one, most recently touched first.
    out.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    out.sort(key=lambda r: r.get("priority", 9))
    try:
        limit = max(1, min(int(limit or 20), _TRACKER_LIST_MAX))
    except (TypeError, ValueError):
        limit = 20
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r.get("status", "?")] = counts.get(r.get("status", "?"), 0) + 1
    shown = min(limit, len(out))
    which = ("in the tracker" if wanted is None else
             f"{status.replace('_', ' ')}" if status else "active (open, in progress or blocked)")
    # Said in words: given "matching"/"shown" alone she reported the 20 shown
    # as all she had (2026-11-24, 194 active).
    summary = (f"{len(out)} beads {which}" + (f" matching '{query}'" if words else "")
               + (f"; these are the top {shown} by priority" if shown < len(out) else "")
               + f". Whole tracker: {sum(counts.values())} beads ("
               + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(counts.items())) + ").")
    return {"ok": True, "summary": summary, "tracker_totals": counts, "matching": len(out), "shown": shown,
            "exported_minutes_ago": age,
            "beads": [{"id": r.get("id"), "title": r.get("title"), "status": r.get("status"),
                       "priority": f"P{r.get('priority')}", "type": r.get("issue_type"),
                       "updated": (r.get("updated_at") or "")[:10]} for r in out[:limit]]}


def get_bead(bead_id: str, base: Optional[Path] = None) -> dict:
    rows, age = _tracker(base)
    if age is None:
        return _no_tracker()
    full = _bead_id(bead_id)
    for r in rows:
        if r.get("id") == full:
            bead = {k: v for k, v in r.items() if v not in (None, "", [], 0) or k == "priority"}
            for k in ("description", "notes", "design", "acceptance_criteria", "close_reason"):
                if k in bead:
                    bead[k] = _clip(bead[k], 4000)
            return {"ok": True, "exported_minutes_ago": age, "bead": bead}
    return {"ok": False, "error": f"no bead {full} in the tracker"}


# A question about the tracker (routes to issue(beads) where a keyword gate
# decides, i.e. off the GPU). "Can you see your development beads?" read as
# chat in gear 2 and no tool ran (2026-11-24). Beads on a necklace don't count:
# the word needs the project around it.
_TRACKER_RE = re.compile(
    r"\b(?:bead|issue) tracker\b|\bbacklog\b|\bopen issues\b|\bGAIA_Project-[a-z0-9.]+\b|\bbd (?:list|ready|show)\b"
    r"|\b(?:your|my|our|development|project|open|active|ready|closed|blocked|p[0-4])\s+(?:\w+\s+)?beads?\b"
    r"|\bbeads?\s+(?:list|tracker|ids?)\b|\bbead\s+[a-z0-9]{3,4}(?:\.\d+)?\b",
    re.IGNORECASE)


def asks_about_tracker(text: str) -> bool:
    return bool(_TRACKER_RE.search(text or ""))
