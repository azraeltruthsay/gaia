"""Sleep-cycle pattern miner (gjuh.3): the outcome ledger, grouped into patterns.

The ledger (outcome_ledger.py, gjuh.2) is written by code at every tool
selection and execution, memory lookup, pushback and unbacked claim. This
reads it in sleep and groups the records into patterns: what she did, how it
turned out, how often, how recently. Code counts; no model reads or judges.

Each pattern carries its evidence: raw count, a decayed weight (recent turns
count more, so a fixed bug fades instead of haunting her), the failure rate
over that weight with a Wilson lower bound as its confidence, first and last
seen, the commonest errors, and a few example turns. Its statement is a plain
past-tense fact ("file(read) via routing: the gate rejected 114 of 354"),
never advice: Core backfires on in-prompt behavioral steering, and the
decision-time recall (gjuh.5) shows facts.

Drills and tests are left out: Simon Says attacks her on purpose, the smoke
battery and unit tests (before 8wom.2 they wrote here) aren't her life.

Output: patterns.json beside the ledger, rewritten whole each run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger("GAIA.PatternMiner")

HALF_LIFE_DAYS = 14.0
MIN_WEIGHT = 3.0          # below this a group is too thin, or has faded
RARE_MIN_WEIGHT = 0.25    # one dispute or unbacked claim, kept about four weeks
EXAMPLES = 3
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-")
# Her own processes: the heartbeat, sleep, Samvega's grounding check (its
# packet id is the fixed "samvega_check", not a uuid, so this comes first).
_SELF_PREFIXES = ("gaia_heartbeat", "sleep", "heartbeat", "samvega")


def patterns_path() -> str:
    from gaia_core.cognition import outcome_ledger
    return os.environ.get("OUTCOME_PATTERNS_PATH") or os.path.join(
        os.path.dirname(outcome_ledger.ledger_path()), "patterns.json")


# ── Whose turn was it ────────────────────────────────────────────────────

def scope(rec: Dict[str, Any]) -> str:
    """'drill' (tests, drills, smoke runs: left out), 'self' (her heartbeat
    and sleep), or 'person'. Unit tests used short fake packet ids ('p1')."""
    from gaia_common.utils.drill import is_machine_session
    sid = str(rec.get("session_id") or "")
    if is_machine_session(sid):
        return "drill"
    if sid.startswith(_SELF_PREFIXES):
        return "self"
    if not _UUID.match(str(rec.get("packet_id") or "")):
        return "drill"
    return "person"


# ── Small helpers ────────────────────────────────────────────────────────

def _weight(ts: float, now: float, half_life_days: float = HALF_LIFE_DAYS) -> float:
    age_days = max(0.0, (now - float(ts or now)) / 86400.0)
    return 0.5 ** (age_days / half_life_days)


def wilson_lower(fails: float, total: float, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = fails / total
    denom = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, (centre - margin) / denom)


_URL = re.compile(r"https?://\S+|\b[\w.-]+:\d{2,5}\b")
_QUOTED = re.compile(r"'[^']{25,}'|\"[^\"]{25,}\"|\[[^\]]{25,}\]")   # short names stay
_NUM = re.compile(r"\d+")


def error_class(err: Any) -> str:
    """'HTTPConnectionPool(host=gaia-mcp, port=8765): Max retries…' and its
    siblings collapse to one class."""
    s = str(err or "").strip()
    if not s:
        return ""
    s = _URL.sub("<url>", s)
    s = _QUOTED.sub("…", s)
    s = _NUM.sub("#", s)
    return s.split("\n", 1)[0][:80]


def _times(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def _date(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def _clip(text: Any, n: int = 140) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


class _Group:
    """Evidence for one pattern: outcomes counted raw and decayed."""

    def __init__(self) -> None:
        self.n = 0
        self.weight = 0.0
        self.outcomes: Counter = Counter()
        self.wout: Dict[str, float] = defaultdict(float)
        self.details: Counter = Counter()   # error classes; for a selection, the tools chosen
        self.first = math.inf
        self.last = 0.0
        self.scopes: Counter = Counter()
        self.examples: List[Dict[str, Any]] = []

    def add(self, rec: Dict[str, Any], outcome: str, now: float, text: str = "", detail: str = "") -> None:
        ts = float(rec.get("ts") or now)
        w = _weight(ts, now)
        self.n += 1
        self.weight += w
        self.outcomes[outcome] += 1
        self.wout[outcome] += w
        if detail:
            self.details[detail] += 1
        self.first = min(self.first, ts)
        self.last = max(self.last, ts)
        self.scopes[scope(rec)] += 1
        self.examples.append({"ts": round(ts, 3), "packet_id": rec.get("packet_id", ""),
                              "outcome": outcome, "text": _clip(text)})
        if len(self.examples) > EXAMPLES * 4:
            self.examples = self.examples[-EXAMPLES * 2:]


# ── Outcome of one record ────────────────────────────────────────────────

def tool_outcome(rec: Dict[str, Any]) -> str:
    if rec.get("ok"):
        return "ok"
    if rec.get("gate") == "rejected":
        return "rejected"
    if "is only for" in str(rec.get("error") or ""):
        return "refused"      # an authority check working as meant, not a bug
    return "failed"


_BAD = ("rejected", "failed", "unparsed", "empty", "disputed", "unbacked")


# ── Mining ───────────────────────────────────────────────────────────────

def mine(records: Iterable[Dict[str, Any]], now: Optional[float] = None) -> Dict[str, Any]:
    now = now or time.time()
    recs = list(records)
    lived = [r for r in recs if scope(r) != "drill"]
    by_packet: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    request_of: Dict[str, str] = {}
    for r in lived:
        pid = str(r.get("packet_id") or "")
        by_packet[pid].append(r)
        if r.get("kind") == "tool_selection" and r.get("request") and pid not in request_of:
            request_of[pid] = str(r["request"])

    groups: Dict[tuple, _Group] = defaultdict(_Group)

    for r in lived:
        kind = r.get("kind")
        pid = str(r.get("packet_id") or "")
        text = request_of.get(pid, "")
        who = scope(r)
        if kind == "tool_execution":
            out = tool_outcome(r)
            groups[("tools", "execution", who, r.get("tool") or "?", r.get("action") or "", r.get("path") or "")].add(
                r, out, now, text, error_class(r.get("error")) if out in ("failed", "refused") else "")
        elif kind == "tool_selection":
            if not r.get("parsed", True):
                out = "unparsed"
            elif not r.get("tool"):
                out = "none"
            else:
                out = "chose"
            groups[("tools", "selection", who, r.get("intent") or "any", r.get("path") or "")].add(
                r, out, now, r.get("request") or text, r.get("tool") or "")
            # what the chosen tool then did, by how she was asked
            if r.get("tool"):
                execs = [e for e in by_packet[pid] if e.get("kind") == "tool_execution"
                         and e.get("tool") == r.get("tool")]
                if execs:
                    out2 = tool_outcome(execs[-1])
                    groups[("tools", "choice", who, r.get("intent") or "any", r.get("tool"))].add(
                        r, out2, now, r.get("request") or text,
                        error_class(execs[-1].get("error")) if out2 in ("failed", "refused") else "")
        elif kind == "memory_lookup":
            # No source searched: a chat turn only checked for an earlier lookup
            # of the same question ('recall'), which is not a miss.
            if r.get("grounded"):
                out = "found"
            elif not r.get("sources"):
                out = "skipped"
            else:
                out = "empty" if not r.get("hits") else "weak"
            groups[("memory", "lookup", who, r.get("mode") or "?")].add(r, out, now, r.get("query") or text)
        elif kind == "pushback":
            for e in by_packet.get(str(r.get("refers_to") or ""), []):
                what = (f"{e.get('tool')}({e.get('action') or ''})" if e.get("kind") == "tool_execution"
                        else f"{e.get('mode')} lookup" if e.get("kind") == "memory_lookup" else "")
                if what:
                    groups[("conversation", "disputed", who, what)].add(r, "disputed", now, r.get("text") or "")
        elif kind == "unbacked_claim":
            for claim in r.get("claims") or []:
                groups[("conversation", "unbacked", who, _clip(claim, 60).lower())].add(
                    r, "unbacked", now, r.get("request") or "")

    patterns = [p for key, g in groups.items() if (p := _pattern(key, g)) is not None]
    patterns.sort(key=lambda p: (-p["confidence"], -p["weight"]))
    return {
        "generated_at": round(now, 3),
        "half_life_days": HALF_LIFE_DAYS,
        "records": len(recs),
        "lived": len(lived),
        "left_out_as_drills": len(recs) - len(lived),
        "patterns": patterns,
    }


def _pattern(key: tuple, g: _Group) -> Optional[Dict[str, Any]]:
    # A dispute or an unbacked claim is rare and always worth keeping
    rare = key[1] in ("disputed", "unbacked")
    if g.weight < (RARE_MIN_WEIGHT if rare else MIN_WEIGHT):
        return None
    bad_w = sum(w for o, w in g.wout.items() if o in _BAD)
    rate = bad_w / g.weight if g.weight else 0.0
    conf = 1.0 if rare else wilson_lower(bad_w, g.weight)
    room, what = key[0], key[1]
    pid = hashlib.sha1("|".join(map(str, key)).encode()).hexdigest()[:10]
    examples = sorted(g.examples, key=lambda e: -e["ts"])[:EXAMPLES]
    return {
        "id": f"pt-{pid}",
        "room": room,
        "kind": what,
        "who": key[2],
        "key": list(key[3:]),
        "statement": statement(key, g),
        "n": g.n,
        "weight": round(g.weight, 2),
        "outcomes": dict(g.outcomes),
        "bad_rate": round(rate, 3),
        "confidence": round(conf, 3),
        "shape": "fails" if rate >= 0.25 else "works" if rate <= 0.05 else "mixed",
        "first_seen": _date(g.first),
        "last_seen": _date(g.last),
        "scopes": dict(g.scopes),
        "details": g.details.most_common(3),
        "examples": examples,
    }


_WHO = {"person": "asked by people", "self": "in my own processes (heartbeat, sleep, checks)"}


def statement(key: tuple, g: _Group) -> str:
    return _statement(key[:2] + key[3:], g).rstrip(".") + f" [{_WHO.get(key[2], key[2])}]."


def _statement(key: tuple, g: _Group) -> str:
    o = g.outcomes
    since = _date(g.first)
    what = key[1]
    if what == "execution":
        tool, action, path = key[2], key[3], key[4]
        parts = [f"{o.get('ok', 0)} of {g.n} succeeded"]
        if o.get("rejected"):
            parts.append(f"the gate rejected {o['rejected']}")
        if o.get("refused"):
            parts.append(f"{o['refused']} refused by authority")
        if o.get("failed"):
            top = next((e for e, _ in g.details.most_common() if e), "")
            parts.append(f"{o['failed']} failed" + (f" (most often: {top})" if top else ""))
        return f"{tool}({action}) via {path or 'any path'}: " + "; ".join(parts) + f", since {since}."
    if what == "selection":
        intent, path = key[2], key[3]
        top = ", ".join(f"{t} {c}" for t, c in g.details.most_common(3))
        s = (f"Tool choice on '{intent}' turns ({path}): chose a tool {o.get('chose', 0)} of {g.n}"
             + (f" ({top})" if top else "") + f", none {o.get('none', 0)}")
        if o.get("unparsed"):
            s += f", unreadable choice {o['unparsed']}"
        return s + f", since {since}."
    if what == "choice":
        intent, tool = key[2], key[3]
        bad = g.n - o.get("ok", 0)
        return (f"When I chose {tool} on '{intent}' turns, it worked {o.get('ok', 0)} of {g.n}"
                + (f" ({bad} did not)" if bad else "") + f", since {since}.")
    if what == "lookup":
        searched = g.n - o.get("skipped", 0)
        if not searched:
            return f"'{key[2]}' turns searched no memory source ({g.n} times), since {since}."
        return (f"'{key[2]}' memory lookups found something {o.get('found', 0)} of {searched} searches"
                f" (nothing at all {o.get('empty', 0)})"
                + (f"; {o['skipped']} more searched nothing" if o.get("skipped") else "")
                + f", since {since}.")
    if what == "disputed":
        return f"A turn that used {key[2]} was disputed by the person {_times(g.n)}, last {_date(g.last)}."
    if what == "unbacked":
        return f"I said \"{key[2]}\" {_times(g.n)} with no write behind it, last {_date(g.last)}."
    return f"{' '.join(map(str, key))}: {g.n}"


# ── Failures become issues (gjuh -> a0aw) ────────────────────────────────
# A tool that keeps failing with an error is a bug with a place to look.
# Filed into her issue ledger as counted evidence (source outcome_ledger),
# where her sleep investigation and CodeMind pick it up.
ISSUE_MIN_CONFIDENCE = 0.3
ISSUE_MIN_FAILED = 3
ISSUE_RECENT_DAYS = 7
ISSUES_PER_RUN = 2
ISSUE_EVIDENCE = 5
_FILED = "patterns_filed.json"


def issue_worthy(p: Dict[str, Any], now: float) -> bool:
    """A tool erroring (not refused by authority, not rejected by her own
    review), often enough, lately, with an error to look up."""
    if p.get("kind") != "execution" or p.get("shape") != "fails" or p.get("who") not in ("person", "self"):
        return False
    if float(p.get("confidence", 0)) < ISSUE_MIN_CONFIDENCE:
        return False
    if (p.get("outcomes") or {}).get("failed", 0) < ISSUE_MIN_FAILED:
        return False
    if not any(d for d, _ in (p.get("details") or [])):
        return False
    try:
        last = time.mktime(time.strptime(p["last_seen"], "%Y-%m-%d")) - time.timezone
    except (KeyError, ValueError):
        return False
    return now - last <= ISSUE_RECENT_DAYS * 86400 + 86400


def file_issues(result: Dict[str, Any], records: List[Dict[str, Any]], now: Optional[float] = None,
                issues_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """File up to ISSUES_PER_RUN new issues for failing tools. Never twice for
    one pattern."""
    from gaia_common.utils import issue_ledger as L
    now = now or time.time()
    base = issues_dir or os.environ.get("GAIA_ISSUES_DIR", "/shared/issues")
    state_path = os.path.join(base, _FILED)
    try:
        with open(state_path, encoding="utf-8") as f:
            filed = json.load(f)
    except (OSError, ValueError):
        filed = {}
    out = []
    for p in result.get("patterns", []):
        if len(out) >= ISSUES_PER_RUN:
            break
        if p["id"] in filed or not issue_worthy(p, now):
            continue
        tool, action, path = (p.get("key") or ["?", "", ""])[:3]
        failing = [r for r in records if r.get("kind") == "tool_execution" and r.get("tool") == tool
                   and (r.get("action") or "") == action and (r.get("path") or "") == path
                   and scope(r) == p["who"] and tool_outcome(r) == "failed"]
        evidence = [L.outcome_evidence_line(r) for r in failing[-ISSUE_EVIDENCE:]]
        if not evidence:
            continue
        top = next(d for d, _ in p["details"] if d)
        res = L.file_issue(
            title=f"{tool}({action}) keeps failing: {top}",
            symptom=(f"{p['statement']} Counted from the outcome ledger by the pattern miner ({p['id']}); "
                     f"the evidence lines are its last failing records."),
            evidence=evidence, source=L.OUTCOME_LEDGER_SOURCE,
            base=Path(base) if issues_dir else None)
        if res.get("ok"):
            filed[p["id"]] = {"issue": res.get("id"), "ts": round(now, 3), "duplicate": bool(res.get("duplicate"))}
            out.append({"pattern": p["id"], **{k: res.get(k) for k in ("id", "duplicate")}})
        else:
            logger.info("pattern issue for %s not filed: %s", p["id"], res.get("error"))
    if out:
        os.makedirs(base, exist_ok=True)
        tmp = state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(filed, f, indent=1)
        os.replace(tmp, state_path)
    return out


def run(ledger_path: Optional[str] = None, out_path: Optional[str] = None,
        now: Optional[float] = None) -> Dict[str, Any]:
    """Mine the ledger, write patterns.json, file issues for failing tools.
    Never raises into sleep."""
    from gaia_core.cognition import outcome_ledger
    try:
        records = list(outcome_ledger.read(ledger_path))
        result = mine(records, now=now)
        out = out_path or patterns_path()
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        os.replace(tmp, out)
        shapes = Counter(p["shape"] for p in result["patterns"])
        summary = {"patterns": len(result["patterns"]), "shapes": dict(shapes),
                   "lived": result["lived"], "left_out": result["left_out_as_drills"], "path": out}
        if os.environ.get("PATTERN_ISSUES_ENABLED", "1") != "0":
            try:
                summary["issues_filed"] = file_issues(result, records, now=now)
            except Exception as e:  # noqa: BLE001
                logger.warning("pattern issues failed: %s", e, exc_info=True)
        return summary
    except Exception as e:  # noqa: BLE001 - a sleep task never takes the cycle down
        logger.warning("pattern mining failed: %s", e, exc_info=True)
        return {"error": str(e)[:200]}
