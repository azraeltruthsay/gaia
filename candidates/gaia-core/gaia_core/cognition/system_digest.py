"""System digest: what her services did, counted by code (gjuh.9, part 2).

A digest, not raw logs. Every warning and error in the services' logs is
grouped by signature (the message with its numbers and addresses taken
out), counted per day, and marked new / rising / steady / falling / stopped.
Beside it: her gear shifts with their trigger and reason, the doctor's
alarms, and, for each open issue in her ledger, whether the error its
evidence quotes is still happening.

That last part is the triage done by hand on 2026-12-08: of 35 stuck
issues, 5 were errors that had stopped days before, and the issue said
nothing about it. A night wake from background work (gi-2d8e35) was one
line in the gear shifts: parked -> awake, reason gpu_wake, at 22:04.

Written to /shared/system/digest.json in sleep; the palace's system wing
renders it (palace_library generator "system_digest"). Read-only, and like
the patterns wing it is never general grounding: a log is evidence of what
the system did, not of what is true in the world.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from gaia_common.utils.turn_review import log_paths, read_log_lines

logger = logging.getLogger("GAIA.SystemDigest")

LOG_DIR = Path(os.environ.get("GAIA_LOG_DIR", "/logs"))
OUT_PATH = Path(os.environ.get("SYSTEM_DIGEST_PATH", "/shared/system/digest.json"))
SERVICES = ("gaia-core", "gaia-mcp", "gaia-web", "gaia-study")
LEVELS = ("WARNING", "ERROR", "CRITICAL")
WINDOW_DAYS = 7
MAX_PER_LEVEL = {"CRITICAL": 40, "ERROR": 80, "WARNING": 120}
_EXAMPLE_CAP = 240

# Signature: the message without what changes from call to call. Timestamps
# go first (whole), then quoted values, hex, numbers; whitespace folds.
_TS = re.compile(r"\[?\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:\+00:00|Z)?\]?")
_QUOTED = re.compile(r"'[^']{0,200}'|\"[^\"]{0,200}\"")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_HEX = re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{12,}\b", re.I)
_NUM = re.compile(r"\d+(?:\.\d+)?")
_PATH = re.compile(r"(?<![\w:])/(?:[\w.@-]+/)+[\w.@-]*")
_URL = re.compile(r"https?://[^\s'\")]+")


def signature(message: str) -> str:
    msg = _TS.sub("#", message)
    msg = _URL.sub("<url>", msg)
    msg = _PATH.sub("<path>", msg)
    msg = _QUOTED.sub("'…'", msg)
    msg = _UUID.sub("<id>", msg)
    msg = _HEX.sub("#", msg)
    msg = _NUM.sub("#", msg)
    return " ".join(msg.split())[:160]


def _trend(last24: int, prev: int, last_seen: datetime, first_seen: datetime, now: datetime) -> str:
    """prev is the daily mean over the window's other days."""
    if now - last_seen > timedelta(hours=24):
        return "stopped"
    if now - first_seen <= timedelta(hours=24):
        return "new"
    if prev and last24 >= 2 * prev:
        return "rising"
    if prev and last24 * 2 <= prev:
        return "falling"
    return "steady"


def scan_logs(services: Iterable[str] = SERVICES, log_dir: Path = LOG_DIR,
              now: Optional[datetime] = None, days: int = WINDOW_DAYS) -> List[dict]:
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=days)
    groups: Dict[tuple, dict] = {}
    for service in services:
        live = log_dir / f"{service}.log"
        for ref, ts, level, logger_name, message in read_log_lines(log_paths(live, rotations=3), since):
            if level not in LEVELS:
                continue
            key = (service, level, logger_name, signature(message))
            g = groups.get(key)
            if g is None:
                g = groups[key] = {"service": service, "level": level, "logger": logger_name,
                                   "signature": key[3], "example": message.strip()[:_EXAMPLE_CAP],
                                   "first_seen": ts, "last_seen": ts, "days": defaultdict(int),
                                   "total": 0, "last24": 0}
            g["total"] += 1
            g["days"][ts.date().isoformat()] += 1
            g["first_seen"] = min(g["first_seen"], ts)
            g["last_seen"] = max(g["last_seen"], ts)
            if now - ts <= timedelta(hours=24):
                g["last24"] += 1
    out = []
    for g in groups.values():
        span_days = max(1.0, (now - max(g["first_seen"], since)).total_seconds() / 86400 - 1)
        prev = (g["total"] - g["last24"]) / span_days
        g["trend"] = _trend(g["last24"], prev, g["last_seen"], g["first_seen"], now)
        g["days"] = dict(sorted(g["days"].items()))
        g["first_seen"] = g["first_seen"].isoformat()
        g["last_seen"] = g["last_seen"].isoformat()
        out.append(g)
    rank = {"CRITICAL": 0, "ERROR": 1, "WARNING": 2}
    out.sort(key=lambda g: (rank.get(g["level"], 3), -g["last24"], -g["total"]))
    kept, per = [], defaultdict(int)
    for g in out:
        per[g["level"]] += 1
        if per[g["level"]] <= MAX_PER_LEVEL.get(g["level"], 40):
            kept.append(g)
    return kept


def gear_shifts(orchestrator: str = "", limit: int = 60) -> Optional[List[dict]]:
    """Her lifecycle transitions, newest last. None when the orchestrator
    can't be reached (the room keeps what it had)."""
    base = orchestrator or os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")
    try:
        with urllib.request.urlopen(f"{base}/lifecycle/history?limit={int(limit)}", timeout=10) as r:
            rows = json.loads(r.read().decode())
    except (OSError, ValueError) as e:
        logger.info("system_digest: no lifecycle history (%s)", e)
        return None
    keep = ("at", "from_state", "to_state", "trigger", "reason", "elapsed_s", "error")
    return [{k: row.get(k) for k in keep} for row in rows if isinstance(row, dict)][-limit:]


def doctor_alarms(path: Path = Path("/shared/doctor/status.json")) -> Optional[dict]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    recent = d.get("recent_alarms") or []
    return {"active": d.get("active_alarms") or [],
            "recent": recent[-15:] if isinstance(recent, list) else [],
            "maintenance_mode": bool(d.get("maintenance_mode"))}


_LOG_EVIDENCE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(?:WARNING|ERROR|CRITICAL)\s*:|\[gaia-[\w-]+\]")


def _evidence_signature(line: str) -> str:
    """A quoted log line's signature; "" for evidence that isn't a log line
    (a turn summary, her own words): there's nothing in the logs to match."""
    if not _LOG_EVIDENCE.search(line or ""):
        return ""
    # Ledger evidence is already normalised ("#" for numbers); drop a
    # "LEVEL:" prefix and a "(+N more)" tail, then sign it like a log line.
    line = re.sub(r"^\s*(?:\[[^\]]*\]\s*)?(?:WARNING|ERROR|CRITICAL|INFO)\s*:\s*", "", line)
    line = re.sub(r"\(\+\d+ more\)\s*$", "", line)
    return signature(line.replace("#", "0"))


def issue_recurrence(signatures: List[dict], issues_dir: Optional[Path] = None) -> Optional[List[dict]]:
    """For each open issue that quotes a log line: is that line still
    happening? Matched on signature prefix, so a quoted fragment counts."""
    try:
        from gaia_common.utils import issue_ledger as L
        issues = [i for i in L.issues(issues_dir).values() if not L._is_closed(i)]
    except Exception as e:  # noqa: BLE001 - the digest never fails on the ledger
        logger.info("system_digest: no issue ledger (%s)", e)
        return None
    out = []
    for issue in issues:
        sigs = [s for s in (_evidence_signature(e) for e in issue.get("evidence") or []) if len(s) >= 24]
        if not sigs:
            continue
        hits = [g for g in signatures if any(s[:60] in g["signature"] or g["signature"][:60] in s for s in sigs)]
        out.append({"id": issue["id"], "title": issue.get("title", ""), "bead": issue.get("bead"),
                    "still_seen": bool(hits),
                    "last24": sum(g["last24"] for g in hits),
                    "last_seen": max((g["last_seen"] for g in hits), default=None)})
    return out


def build(now: Optional[datetime] = None, log_dir: Path = LOG_DIR, orchestrator: str = "",
          issues_dir: Optional[Path] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    sigs = scan_logs(log_dir=log_dir, now=now)
    return {
        "generated_at": now.isoformat(),
        "window_days": WINDOW_DAYS,
        "services": list(SERVICES),
        "signatures": sigs,
        "gear_shifts": gear_shifts(orchestrator),
        "doctor": doctor_alarms(),
        "issues": issue_recurrence(sigs, issues_dir),
    }


def run(out_path: Path = OUT_PATH) -> dict:
    started = time.monotonic()
    digest = build()
    prev = None
    try:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    for part in ("gear_shifts", "doctor", "issues"):  # unreachable source: keep the last one
        if digest[part] is None and prev:
            digest[part] = prev.get(part)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(digest, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out_path)
    trends = defaultdict(int)
    for g in digest["signatures"]:
        trends[g["trend"]] += 1
    return {"signatures": len(digest["signatures"]), "trends": dict(trends),
            "gear_shifts": len(digest["gear_shifts"] or []),
            "issues_still_seen": sum(1 for i in digest["issues"] or [] if i["still_seen"]),
            "seconds": round(time.monotonic() - started, 1)}
