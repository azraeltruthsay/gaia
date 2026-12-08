"""Initiative review: what she looks into when nobody is asking (gjuh.9, part 3).

The Initiative Loop never had a topic: nothing in live code added one (eikr),
and its prompt asked her to call add_topic / resolve_topic / write_file,
tools she doesn't have. Here code finds the topics and she judges them.

Topics come from the system digest (system_digest.py), counted by code:
  - an error that is new or rising in a service's logs;
  - a warning that is rising and frequent;
  - being woken from parked soon after she parked for idleness;
  - an open issue whose quoted error hasn't been seen in the window.
Each carries its evidence. A topic whose condition clears (the error stops,
the issue closes) is resolved by code with that reason.

For the topic at the top she is shown the evidence and writes one block,
like samvega_review: ISSUE (+ SYMPTOM, CAUSE) and code files it in her issue
ledger with that evidence (self-repair takes it from there); NOTE, kept on
the topic (on the issue, for an issue topic); or DISMISS with a reason,
which keeps the topic away for a week.

Calls go through chat_generator, so a review never wakes her.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from gaia_core.cognition import topic_manager as tm

logger = logging.getLogger("GAIA.InitiativeReview")

DIGEST_PATH = Path(os.environ.get("SYSTEM_DIGEST_PATH", "/shared/system/digest.json"))
RECHECK_AFTER_S = 24 * 3600     # a topic she looked at waits a day before she sees it again
DISMISS_FOR_S = 7 * 24 * 3600
WAKE_BOUNCE_MIN = 15            # woken within this long after an idle park
RISING_WARNING_MIN = 20         # a rising warning needs this many in the last day

SYSTEM = ("You are GAIA. Nobody is asking you anything; you are looking into something about your "
          "own systems that code noticed in your logs.")

INSTRUCTION = """Write one of these:

ISSUE: a short title, when this is a bug that will keep happening until code is changed
SYMPTOM: what goes wrong, in one sentence
CAUSE: your guess at the cause, naming the file or function if you know it, or unknown

or:
NOTE: what you make of it, in one or two sentences, when it isn't a bug or you can't tell yet

or, only if it is expected and harmless:
DISMISS: why"""

_FIELD = re.compile(r"^\s*[-*]?\s*\**(ISSUE|SYMPTOM|CAUSE|NOTE|DISMISS)\**\s*:\**\s*(.*)$", re.I)


def _when(iso: str) -> str:
    try:
        from gaia_common.utils.locality import local_now
        return datetime.fromisoformat(iso).astimezone(local_now().tzinfo).strftime("%a %b %d %H:%M %Z")
    except Exception:  # noqa: BLE001 - shown as written
        return iso or "?"


# ── Topics from the digest ──────────────────────────────────────────────

def candidates(digest: dict, now: Optional[datetime] = None) -> Dict[str, dict]:
    """key -> topic fields, for everything in the digest worth looking into."""
    now = now or datetime.now(timezone.utc)
    out: Dict[str, dict] = {}
    for g in digest.get("signatures") or []:
        level, trend, svc = g.get("level"), g.get("trend"), g.get("service", "?")
        if level in ("ERROR", "CRITICAL") and trend in ("new", "rising"):
            urgency = 0.95 if level == "CRITICAL" else 0.8
        elif level == "WARNING" and trend == "rising" and g.get("last24", 0) >= RISING_WARNING_MIN:
            urgency = 0.5
        else:
            continue
        what = "new" if trend == "new" else "rising"
        out[f"sig:{svc}:{level}:{g.get('signature', '')}"] = {
            "topic": f"A {what} {level.lower()} in {svc}: {g.get('signature', '')[:120]}",
            "urgency": urgency, "novelty_score": 0.9 if trend == "new" else 0.6,
            "evidence": [
                f"{svc} {level}: {g.get('example', '')}",
                f"{g.get('last24', 0)} in the last day, {g.get('total', 0)} in {digest.get('window_days', 7)} days; "
                f"first {_when(g.get('first_seen', ''))}, last {_when(g.get('last_seen', ''))}; from {g.get('logger', '?')}",
            ],
        }
    bounces = []
    shifts = digest.get("gear_shifts") or []
    for prev, cur in zip(shifts, shifts[1:]):
        if (prev.get("trigger") == "idle_timeout" and prev.get("to_state") == "parked"
                and cur.get("trigger") == "wake_signal" and cur.get("from_state") == "parked"):
            try:
                gap = (datetime.fromisoformat(cur["at"]) - datetime.fromisoformat(prev["at"])).total_seconds() / 60
            except (KeyError, ValueError):
                continue
            if gap <= WAKE_BOUNCE_MIN:
                bounces.append(f"parked for idleness {_when(prev['at'])}, woken {gap:.0f} min later "
                               f"(reason {cur.get('reason')})")
    if bounces:
        out["gear:wake_after_idle_park"] = {
            "topic": f"Woken {len(bounces)} time(s) soon after parking for idleness",
            "urgency": 0.6, "novelty_score": 0.5, "evidence": bounces[-8:],
        }
    for i in digest.get("issues") or []:
        if not i.get("still_seen"):
            out[f"issue:{i['id']}"] = {
                "topic": f"The error quoted by issue {i['id']} ({i.get('title', '')}) wasn't seen in "
                         f"{digest.get('window_days', 7)} days",
                "urgency": 0.4, "novelty_score": 0.3, "issue_id": i["id"],
                "evidence": [f"issue {i['id']}: {i.get('title', '')}; its quoted error: not in the logs "
                             f"since the digest's window began"],
            }
    return out


def refresh(digest: dict, path: Optional[str] = None, now: Optional[datetime] = None) -> dict:
    """Add new topics, refresh the evidence on open ones, resolve the cleared."""
    path = path or tm.topic_cache_path()
    now_ts = (now or datetime.now(timezone.utc)).timestamp()
    found = candidates(digest, now)
    cache = tm._load_topic_cache(path)
    by_key = {t.get("key"): t for t in cache if t.get("key")}
    added = cleared = 0
    for key, fields in found.items():
        t = by_key.get(key)
        if t is None:
            cache.append({"topic_id": f"topic-{len(cache) + 1}", "key": key, "source": "system_digest",
                          "emotional_weight": 0.3, "relevance_to_current_context": 0.5,
                          "surface": True, "resolved": False, "last_discussed": None,
                          "created": now_ts, "notes": [], **fields})
            added += 1
        elif not t.get("resolved"):
            t.update({k: v for k, v in fields.items() if k in ("topic", "evidence", "urgency")})
        elif t.get("resolved_by") == "code" or (t.get("dismissed_until") and t["dismissed_until"] <= now_ts):
            # back after code cleared it, or her dismissal has run out
            t.update(resolved=False, resolved_by=None, resolved_reason=None, dismissed_until=None, **fields)
            added += 1
        # else: she dismissed it (for now) or filed it as an issue; the ledger has it
    for t in cache:
        key = t.get("key")
        if key and t.get("source") == "system_digest" and not t.get("resolved") and key not in found:
            t.update(resolved=True, resolved_by="code", resolved_reason="no longer in the digest",
                     last_discussed=now_ts)
            cleared += 1
    tm._save_topic_cache(path, cache)
    return {"added": added, "cleared": cleared, "open": sum(1 for t in cache if not t.get("resolved"))}


def next_topic(path: Optional[str] = None, now_ts: Optional[float] = None) -> Optional[dict]:
    now_ts = now_ts or time.time()
    for t in tm.prioritize_topics(path or tm.topic_cache_path(), top_n=None):
        if t.get("source") != "system_digest" or not t.get("evidence"):
            continue
        if (t.get("reviewed_at") or 0) > now_ts - RECHECK_AFTER_S:
            continue
        return t
    return None


# ── Her review ──────────────────────────────────────────────────────────

def view(t: dict) -> str:
    lines = [f"Topic: {t.get('topic', '')}", "What code found:"]
    lines += [f"- {e}" for e in t.get("evidence") or []]
    for n in (t.get("notes") or [])[-2:]:
        lines.append(f"You noted before: {n.get('text', '')[:300]}")
    return "\n".join(lines)


def parse(answer: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in (answer or "").splitlines():
        m = _FIELD.match(line)
        if m and m.group(2).strip():
            out.setdefault(m.group(1).lower(), m.group(2).strip())
    for kind in ("dismiss", "issue", "note"):
        if out.get(kind):
            return {"kind": kind, **out}
    # SYMPTOM and CAUSE without a heading (Core does this): what she makes of
    # it, kept as a note; filing an issue takes the ISSUE line.
    said = " ".join(f"{k.title()}: {out[k]}" for k in ("symptom", "cause") if out.get(k))
    return {"kind": "note", "note": said, **out} if said else {}


def _act(t: dict, decision: Dict[str, str], shown: str, path: str, now_ts: float) -> str:
    from gaia_common.utils import issue_ledger as L
    kind = decision.get("kind")
    updates: Dict[str, object] = {"reviewed_at": now_ts, "last_discussed": now_ts}
    notes = list(t.get("notes") or [])
    if kind == "dismiss":
        updates.update(resolved=True, resolved_by="GAIA", resolved_reason=decision["dismiss"],
                       dismissed_until=now_ts + DISMISS_FOR_S)
        outcome = "dismissed"
    elif kind == "note":
        notes.append({"ts": now_ts, "text": decision["note"]})
        if t.get("issue_id"):
            L.note_issue(t["issue_id"], f"Initiative review: {decision['note']}")
        outcome = "note"
    else:
        L.record_shown(shown.splitlines())
        r = L.file_issue(decision["issue"], decision.get("symptom") or decision["issue"],
                         list(t.get("evidence") or []), suspected_cause=decision.get("cause") or "unknown",
                         source="initiative")
        if r.get("ok"):
            updates.update(resolved=True, resolved_by="GAIA", resolved_reason=f"filed as {r['id']}",
                           issue_id=r["id"])
            outcome = f"issue {r['id']}" + (" (already open)" if r.get("duplicate") else "")
        else:
            notes.append({"ts": now_ts, "text": f"issue not filed: {r.get('error')}"})
            outcome = f"issue refused: {r.get('error')}"
    updates["notes"] = notes[-10:]
    tm.update_topic(path, t["topic_id"], updates)
    return outcome


def run(generate: Callable[[List[dict]], str], digest_path: Path = DIGEST_PATH,
        path: Optional[str] = None, max_topics: int = 1) -> Optional[dict]:
    """Refresh topics from the digest, then review up to `max_topics`.
    None when there is no digest yet."""
    path = path or tm.topic_cache_path()
    try:
        digest = json.loads(Path(digest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.info("initiative review: no system digest yet")
        return None
    result: dict = {"refresh": refresh(digest, path), "reviewed": []}
    for _ in range(max_topics):
        t = next_topic(path)
        if t is None:
            break
        shown = view(t)
        answer = generate([{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": f"{shown}\n\n{INSTRUCTION}"}])
        decision = parse(answer)
        now_ts = time.time()
        if decision:
            outcome = _act(t, decision, shown, path, now_ts)
        else:
            tm.update_topic(path, t["topic_id"], {"reviewed_at": now_ts})
            outcome = "no answer"
        logger.info("Initiative review %s (%s): %s", t["topic_id"], t.get("key"), outcome)
        result["reviewed"].append({"topic_id": t["topic_id"], "key": t.get("key"), "outcome": outcome})
    return result

