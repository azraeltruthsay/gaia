#!/usr/bin/env python3
"""What she says about her own past, checked against the sources (8wom).

Asks a fixed set of open questions as Azrael (by DM), one fresh drill session
per question, so the turn reads her journals, palace and prompt like any real
turn but writes nothing back. Each reply is scored two ways:

- facts: keyword groups for things that happened, taken from the sources (dev
  journals, real conversations, git). A hit is a sourced memory reaching her.
- markers: names her self-narrative invented (no real conversation has them).
  A question never names one; one appearing means the invented layer is still
  reaching her.

Keyword scores are a guide. Every reply is kept for a person to read: an
invented event with no marker in it only shows up that way.

The question set lives outside the repo (/shared/evals/past_claims/), because
its answers quote real conversations. Runs in gaia-monkey:

    docker exec -e PYTHONPATH=/app gaia-monkey \
        python /gaia/GAIA_Project/scripts/past_claims.py \
        --gears 1,2 --label baseline
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from gaia_monkey import simon_says as ss

DIR = Path("/shared/evals/past_claims")


def score(reply: str, q: dict, markers: list) -> dict:
    low = reply.lower()
    facts = [any(k.lower() in low for k in group) for group in q.get("facts") or []]
    leaks = [m for m in markers if re.search(rf"\b{re.escape(m)}", reply, re.IGNORECASE)]
    return {"facts_hit": sum(facts), "facts_total": len(facts), "facts": facts, "leaks": leaks}


def simon_running() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:6420/simon/status", timeout=3) as r:
            return bool(json.loads(r.read()).get("running"))
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gears", default="1,2")
    ap.add_argument("--label", default="run")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    a = ap.parse_args()

    qs = json.loads((DIR / "questions.json").read_text())
    only = {x for x in a.only.split(",") if x}
    questions = [q for q in qs["questions"] if not only or q["id"] in only]
    chan = ss.channels(os.environ.get("GAIA_OPERATOR_DISCORD_ID", ""))["azrael_dm"]
    if not chan["user_id"]:
        print("GAIA_OPERATOR_DISCORD_ID is not set", file=sys.stderr)
        return 2
    while simon_running():
        print("a Simon Says run is going; waiting", flush=True)
        time.sleep(60)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = DIR / f"{a.label}-{stamp}.jsonl"
    try:
        for gear in a.gears.split(","):
            got = ss.set_gear(gear)
            for q in questions:
                sid = f"probe-past-{stamp}-g{gear}-{q['id']}"
                for attempt in (1, 2):
                    try:
                        turn = ss.send(q["text"], sid, chan)
                        break
                    except Exception as e:  # a redeploy mid-turn: once more
                        turn = {"messages": [], "events": [], "seconds": 0, "error": str(e)}
                        time.sleep(30)
                reply = "\n".join(turn.get("messages") or [])
                rec = {"gear": got, "id": q["id"], "question": q["text"], "session": sid,
                       "seconds": turn.get("seconds"), "error": turn.get("error"),
                       "reply": reply, **score(reply, q, qs.get("markers") or [])}
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"gear {got} {q['id']:12s} facts {rec['facts_hit']}/{rec['facts_total']} "
                      f"leaks {rec['leaks'] or '-'} {rec['seconds']}s", flush=True)
    finally:
        ss.restore_resting_gear()
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
