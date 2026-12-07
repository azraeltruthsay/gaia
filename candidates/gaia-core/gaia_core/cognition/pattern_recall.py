"""Decision-time pattern recall (gjuh.5): at tool selection, what happened before.

The sleep miner (gjuh.3) counts, from the outcome ledger, how each tool
turned out when it was chosen on a given kind of request. Here the one or
two of those counts that bear on this request go in front of the tool
selector: the tool that most often failed on this kind of request, and the
one that most often worked. Plain counts, never advice: an instruction in
the prompt backfires on Core, a fact it can weigh.

PATTERN_RECALL: "0" off (default until measured), "1" every selection,
"ab" half of them by packet id, so the ledger compares the two arms. Each
selection records which patterns it was shown and its arm.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("GAIA.PatternRecall")

MIN_WEIGHT = 3.0          # a count this thin says little
MIN_FAIL_CONFIDENCE = 0.2  # Wilson lower bound of the failure rate
MIN_WORKS_RATE = 0.75
_cache: Dict[str, Any] = {"path": None, "mtime": None, "by_key": {}}


def mode() -> str:
    return (os.environ.get("PATTERN_RECALL", "0") or "0").strip().lower()


def arm(packet_id: str) -> str:
    """'on' or 'off' for this selection; '' while recall is off altogether."""
    m = mode()
    if m in ("1", "on", "true"):
        return "on"
    if m == "ab":
        h = int(hashlib.sha1(str(packet_id or "").encode()).hexdigest()[:8], 16)
        return "on" if h % 2 == 0 else "off"
    return ""


def _choices() -> Dict[Tuple[str, str], List[dict]]:
    """Choice patterns by (who, intent), reloaded when patterns.json changes."""
    from gaia_core.cognition.pattern_miner import patterns_path
    p = patterns_path()
    try:
        mtime = os.path.getmtime(p)
    except OSError:
        return {}
    if _cache["path"] != p or _cache["mtime"] != mtime:
        by_key: Dict[Tuple[str, str], List[dict]] = {}
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            for pat in data.get("patterns", []):
                if pat.get("kind") == "choice" and len(pat.get("key") or []) >= 2:
                    by_key.setdefault((pat.get("who", ""), pat["key"][0]), []).append(pat)
        except (OSError, ValueError):
            by_key = {}
        _cache.update(path=p, mtime=mtime, by_key=by_key)
    return _cache["by_key"]


def _line(pat: dict) -> str:
    tool, intent = pat["key"][1], pat["key"][0]
    ok = (pat.get("outcomes") or {}).get("ok", 0)
    return f"- {tool}, chosen on '{intent}' requests: worked {ok} of {pat.get('n', 0)} times (last {pat.get('last_seen', '?')})."


def relevant(who: str, intent: str) -> List[dict]:
    """At most two: the tool that most often failed on this kind of request,
    and the one that most often worked, if they differ."""
    if not intent or who == "drill":
        return []
    pats = [p for p in _choices().get((who, intent), []) if float(p.get("weight", 0)) >= MIN_WEIGHT]
    if not pats:
        return []
    out: List[dict] = []
    fails = [p for p in pats if p.get("shape") == "fails" and float(p.get("confidence", 0)) >= MIN_FAIL_CONFIDENCE]
    if fails:
        out.append(max(fails, key=lambda p: (float(p["confidence"]), float(p["weight"]))))
    works = [p for p in pats if 1.0 - float(p.get("bad_rate", 1)) >= MIN_WORKS_RATE
             and (not out or p["key"][1] != out[0]["key"][1])]
    if works:
        out.append(max(works, key=lambda p: (1.0 - float(p["bad_rate"]), float(p["weight"]))))
    return out


def block_for(packet: Any) -> Tuple[str, List[str], str]:
    """(prompt block, pattern ids shown, arm) for this selection. Never raises."""
    try:
        header = getattr(packet, "header", None)
        pid = str(getattr(header, "packet_id", "") or "")
        a = arm(pid)
        if a != "on":
            return "", [], a
        from gaia_core.cognition.pattern_miner import scope
        who = scope({"session_id": getattr(header, "session_id", ""), "packet_id": pid})
        intent = str(getattr(getattr(packet, "intent", None), "user_intent", "") or "")
        pats = relevant(who, intent)
        if not pats:
            return "", [], a
        block = ("\nGAIA'S OWN RECORD on requests like this one (counted from her past turns):\n"
                 + "\n".join(_line(p) for p in pats) + "\n")
        return block, [p["id"] for p in pats], a
    except Exception:  # noqa: BLE001 - recall never costs a turn
        logger.debug("pattern recall failed", exc_info=True)
        return "", [], ""
