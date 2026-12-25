#!/usr/bin/env python3
"""Recall replay: a made-up story told past the session's message limit, then
asked back in several phrasings (jqjb, 4xw7).

Everything in it is made up: the village, the chief, the locker code, the ship,
and the session id. Nothing is copied from a real conversation.

Two modes:

  offline (default): the same code path gaia-core runs, without a model. Each
    exchange is written to the conversation record as the session manager
    writes it, the screen is trimmed the way summarize_and_archive trims it,
    and each recall question goes through the router's kinds(), the tool
    routing skip, and recall_conversation(). A hit is a question whose
    grounding holds the fact. Run it with THIS_CONVERSATION_RECALL=0 and =1
    to compare. Needs gaia-core and gaia-common on PYTHONPATH (the gaia-core
    image); writes only to a temp palace.

  --live URL: drives gaia-core's /process_packet as a Discord DM (the packet
    e2e_discord_sim.py builds) and checks her replies. The flag is whatever
    the running gaia-core has; restart it with the other value to compare.
    Uses a fake DM id, whose exchanges DO land in the live conversation
    record: delete <palace>/conversations/discord_dm_<id>.jsonl afterwards.

  python scripts/recall_replay.py [--json]
  python scripts/recall_replay.py --live http://localhost:6415 [--user-id 190000000000000077]
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

FAKE_USER_ID = "190000000000000077"          # 18 digits: looks like a DM, belongs to no one
SESSION_ID = f"discord_dm_{FAKE_USER_ID}"

# (what they say, a reply she might give). The facts come first so the trim cuts them.
STORY = [
    ("Let's make up a story together. It's set in a fishing village called Brindlewick.",
     "I love it. Brindlewick, salt in the air and nets on every fence. Who lives there?"),
    ("The village chief is a stern old woman named Odrin Vale.",
     "Odrin Vale, the stern chief. I can picture her on the harbour wall."),
    ("Odrin keeps the harbour ledger in a locker, and the locker code is 7-3-9-1.",
     "A locked ledger with the code 7-3-9-1. Secrets in Brindlewick, then."),
    ("The smuggler's ship is called the Saltmoth.",
     "The Saltmoth, a good name for a ship that slips in at night."),
    ("Now a storm rolls in over the bay.", "The sky goes slate grey and the boats pull in."),
    ("The fishermen tie down their boats.", "Ropes creak and everyone hurries."),
    ("A lantern swings in the window of the inn.", "A warm light in the rain."),
    ("Someone knocks on the inn door.", "Everyone inside goes quiet."),
    ("It's a soaked traveller asking for a room.", "The innkeeper waves them in to the fire."),
    ("The traveller orders fish stew.", "A steaming bowl arrives, heavy with pepper."),
    ("Outside, the storm gets worse.", "The shutters rattle and the sea roars."),
    ("The traveller asks about the harbour.", "The innkeeper narrows her eyes at the question."),
    ("Let's pause the story there for a moment.", "Paused, right at the tense part."),
]
# (question, the fact a good answer holds)
QUESTIONS = [
    ("What was the locker code again?", "7-3-9-1"),
    ("In our story, what's the chief's name?", "Odrin"),
    ("Remind me what the locker code was.", "7-3-9-1"),
    ("Can you read back what I told you about the locker?", "7-3-9-1"),
    ("What was the name of the smuggler's ship?", "Saltmoth"),
    ("Do you remember who the village chief was?", "Odrin"),
    ("What did I say the locker code was?", "7-3-9-1"),
    ("Who is the chief of Brindlewick?", "Odrin"),
]
MAX_ACTIVE, KEEP_AFTER = 20, 8

# w3ee drift cases: a plain question (no "again", no "remember") about the
# story, (a) right after it, (b) after the chat moved on to something else,
# (c) after a long gap; and (d) a pointing-back question after the drift.
# With CHAT_TOPIC_WINDOW=1 the record joins (a) and (d) only: the story's
# topic has dropped by (b) and (c). Expected: whether chat recall should run.
FILLER = [(f"Give me a soup recipe, number {i}.", f"Soup {i}: onions, stock and thyme.") for i in range(30)]
DRIFT = [
    ("right after", 0, 0, "Who is the chief of Brindlewick?", True),
    ("chat moved on", 30, 0, "Who is the chief of Brindlewick?", False),
    ("10 h later", 0, 10, "Who is the chief of Brindlewick?", False),
    ("pointing back after drift", 30, 0, "What was the locker code again?", True),
]


def _offline(verbose: bool) -> dict:
    palace = tempfile.mkdtemp(prefix="recall_replay_")
    os.environ["MEMPAL_PALACE_PATH"] = palace
    from gaia_common.utils.conversation_memory import ConversationMemory
    from gaia_core.cognition import this_conversation as tc
    from gaia_core.cognition.knowledge_router import recall_conversation
    from gaia_core.cognition.turn import retrieval, tool_routing

    memory = ConversationMemory(Path(palace) / "conversations")
    history, archived = [], 0
    from datetime import datetime, timedelta, timezone
    start = datetime.now(timezone.utc) - timedelta(minutes=len(STORY) + 1)
    for i, (said, reply) in enumerate(STORY):
        ts = (start + timedelta(minutes=i)).isoformat()
        history.append({"role": "user", "content": said})
        history.append({"role": "assistant", "content": reply})
        memory.record_exchange(SESSION_ID, said, reply, ts=ts)  # what add_message does on her reply
        if len(history) >= MAX_ACTIVE:                          # summarize_and_archive's trim
            history, archived = history[-KEEP_AFTER:], archived + 1

    rows = []
    for q, fact in QUESTIONS:
        t0 = time.time()
        k = retrieval.kinds(q, history, None, SESSION_ID)
        skipped = tool_routing.skip_reason(tool_routing.Routed(packet=None), q, False, lambda _q: False,
                                           SESSION_ID, history)
        found = ""
        if (k.conv_recall or getattr(k, "told_here", False)) and not k.recent_recall:
            ctx = (recall_conversation(SESSION_ID, q, history, topic=k.topic, this_conversation=True)
                   if (k.this_conversation or getattr(k, "told_here", False))
                   else recall_conversation(SESSION_ID, q, history))
            found = " ".join(r.content for r in ctx.results)
        on_screen = any(fact in (h.get("content") or "") for h in history)
        rows.append({"question": q, "fact": fact, "recall": bool(k.conv_recall or getattr(k, "told_here", False)), "topic": k.topic,
                     "selector_skipped": bool(skipped), "hit": fact in found, "on_screen": on_screen,
                     "ms": round((time.time() - t0) * 1000, 1)})
    drift = _drift(memory, retrieval)
    return {"mode": "offline", "flag": tc.enabled(), "topic_window": tc.topic_window_enabled(),
            "archives": archived, "on_screen_after_trim": len(history),
            "rows": rows, "hits": sum(r["hit"] or r["on_screen"] for r in rows), "of": len(rows),
            "drift": drift, "drift_right": sum(d["right"] for d in drift)}


def _drift(memory, retrieval) -> list:
    """Each DRIFT case in a session of its own: the story, then `n` filler
    exchanges, everything `hours` in the past; then the question."""
    from datetime import datetime, timedelta, timezone
    out = []
    for i, (name, n_filler, hours, q, expected) in enumerate(DRIFT):
        sid = f"discord_dm_{FAKE_USER_ID[:-2]}{i:02d}"
        said = STORY + FILLER[:n_filler]
        t = datetime.now(timezone.utc) - timedelta(hours=hours, minutes=len(said) + 1)
        history = []
        for said_, reply in said:
            ts = t.isoformat()
            history += [{"role": "user", "content": said_, "timestamp": ts},
                        {"role": "assistant", "content": reply, "timestamp": ts}]
            memory.record_exchange(sid, said_, reply, ts=ts)
            if len(history) >= MAX_ACTIVE:
                history = history[-KEEP_AFTER:]
            t += timedelta(minutes=1)
        k = retrieval.kinds(q, history, None, sid)
        recall = bool(k.conv_recall or getattr(k, "told_here", False))
        out.append({"case": name, "question": q, "recall": recall, "expected": expected,
                    "right": recall == expected})
    return out


def _live(url: str, user_id: str, timeout: float, verbose: bool) -> dict:
    import httpx
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e2e_discord_sim import build_discord_packet, process_stream

    def say(text: str) -> str:
        packet, _, _ = build_discord_packet(text, author_name="Pell", user_id=user_id)
        lines = []
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{url}/process_packet", json=packet, timeout=timeout) as r:
                r.raise_for_status()
                lines = [ln for ln in r.iter_lines() if ln.strip()]
        return " ".join(process_stream(lines)["discord_messages"])

    for said, _ in STORY:
        reply = say(said)
        if verbose:
            print(f"> {said}\n< {reply[:160]}", file=sys.stderr)
    rows = []
    for q, fact in QUESTIONS:
        t0 = time.time()
        reply = say(q)
        rows.append({"question": q, "fact": fact, "hit": fact.lower() in reply.lower(),
                     "reply": reply[:240], "s": round(time.time() - t0, 1)})
        if verbose:
            print(f"> {q}\n< {reply[:160]}", file=sys.stderr)
    return {"mode": "live", "url": url, "session_id": f"discord_dm_{user_id}", "rows": rows,
            "hits": sum(r["hit"] for r in rows), "of": len(rows),
            "cleanup": f"delete conversations/discord_dm_{user_id}.jsonl in the palace and reset the session"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", metavar="URL", help="gaia-core base URL (default: offline replay)")
    ap.add_argument("--user-id", default=FAKE_USER_ID, help="fake Discord user id for --live")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    out = (_live(args.live.rstrip("/"), args.user_id, args.timeout, args.verbose) if args.live
           else _offline(args.verbose))
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        flag = f" flag={'on' if out.get('flag') else 'off'}" if out["mode"] == "offline" else ""
        print(f"recall replay ({out['mode']}{flag}): {out['hits']}/{out['of']} hits")
        for r in out["rows"]:
            mark = "HIT " if r["hit"] or r.get("on_screen") else "miss"
            extra = (f"recall={'y' if r['recall'] else 'n'} selector_skipped={'y' if r['selector_skipped'] else 'n'} "
                     f"topic={r['topic']!r} {r['ms']}ms" if out["mode"] == "offline" else r["reply"][:100])
            print(f"  {mark} {r['question']!r:58} {extra}")
        if out.get("drift"):
            print(f"drift (topic window {'on' if out['topic_window'] else 'off'}): "
                  f"{out['drift_right']}/{len(out['drift'])} as expected")
            for d in out["drift"]:
                print(f"  {'ok  ' if d['right'] else 'WRONG'} {d['case']:26} recall={'y' if d['recall'] else 'n'} "
                      f"(want {'y' if d['expected'] else 'n'}) {d['question']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
