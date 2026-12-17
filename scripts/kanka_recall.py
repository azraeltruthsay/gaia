#!/usr/bin/env python3
"""Ask her questions about the campaign and score what she does (GAIA_Project-6lz7).

The questions and answers come from kanka_questions.py (made by code from a
Kanka snapshot). Each is asked through the gaia CLI's own client, signed with
the operator's key, so the conversation is his alone and the DM-only side of
the campaign is open to her (campaign_scope). Sessions start "probe-kanka-",
so they are drills: they leave her memory alone and go to the drill archive
after the run.

Scored per answer:
  right       an accepted form of the answer is in her reply
  abstained   she said she has no record of it
  looked_up   she used a campaign tool in that turn
  invented    for a name not in the campaign: she described them anyway
"again" pairs ask a question, then another, then the first again in the same
conversation: does she keep what she found (right again, without looking up)?

Everything it writes holds DM-only material and stays local.

    python3 -I scripts/kanka_recall.py --questions /gaia/gaia-instance/evals/kanka/questions.jsonl \\
        --out /gaia/gaia-instance/evals/kanka/runs --n 30
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gaia-cli"))

MIX = {"fact": 0.4, "two_step": 0.2, "absent": 0.2, "changed": 0.05}   # the rest: again pairs
ABSTAIN = re.compile(r"\b(no record|not in (the|my)|isn't in|is not in|don't have|do not have|couldn't find|"
                     r"could not find|can't find|cannot find|no (entry|mention|one by that name)|not (recorded|listed)|"
                     r"unfamiliar|don't know (of )?(anyone|anything|a|who)|not aware of)\b", re.I)
CAMPAIGN_TOOLS = ("kanka", "worldbuild", "campaign")


def mentions(text: str, names) -> bool:
    t = text.casefold()
    return any(re.search(r"(?<![\w'])" + re.escape(n.casefold()) + r"(?![\w'])", t) for n in names if n)


def score(q: dict, text: str, tools: list) -> dict:
    abstained = bool(ABSTAIN.search(text))
    looked = any(any(c in t.casefold() for c in CAMPAIGN_TOOLS) for t in tools)
    out = {"looked_up": looked, "abstained": abstained}
    if q["kind"] == "absent":
        out["right"] = abstained
        out["invented"] = not abstained
    else:
        out["right"] = mentions(text, q.get("accept") or [q["answer"]])
    return out


def pick(qs: list, n: int, seed: int) -> tuple:
    """A mix of the kinds, and again pairs drawn from the one-fact questions."""
    rng = random.Random(seed)
    by: dict = {}
    for q in qs:
        by.setdefault(q["kind"], []).append(q)
    chosen = []
    for kind, share in MIX.items():
        pool = by.get(kind, [])
        k = min(len(pool), max(1 if pool else 0, round(n * share)))
        chosen += rng.sample(pool, k)
    used = {q["id"] for q in chosen}
    rest = [q for q in by.get("fact", []) if q["id"] not in used]
    pairs = max(0, (n - len(chosen)) // 2)
    firsts = rng.sample(rest, min(pairs, len(rest)))
    used |= {q["id"] for q in firsts}
    rest = [q for q in rest if q["id"] not in used]
    seconds = rng.sample(rest, min(len(firsts), len(rest)))
    rng.shuffle(chosen)
    return chosen, list(zip(firsts, seconds))


class Quiet:
    """The CLI's printer, writing nothing (the run keeps her text itself)."""
    def __new__(cls):
        from gaia_cli import chat
        return chat.Printer(write=lambda s: None, tty=False)


def ask(prompt: str, session: str, key: bytes) -> dict:
    from gaia_cli import chat
    t = time.time()
    turn = chat.send(None, prompt, session, key, printer=Quiet())
    return {"text": turn.text, "tools": turn.tools, "errors": turn.errors, "seconds": round(time.time() - t, 1)}


def archive(prefix: str, label: str) -> None:
    from gaia_cli import chat
    req = urllib.request.Request(chat.endpoint("core") + "/drills/archive", method="POST",
                                 data=json.dumps({"prefix": prefix, "label": label}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=60).read()
    except OSError as e:
        print(f"archiving the drill sessions failed: {e}", flush=True)


def run(questions: Path, out_dir: Path, n: int, seed: int) -> Path:
    from gaia_cli import chat
    key = chat.load_key()
    if not key:
        raise SystemExit("no gaia CLI key: without it she can't open the DM's side of the campaign")
    qs = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    singles, pairs = pick(qs, n, seed)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    prefix = f"probe-kanka-{run_id}-"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_id}.jsonl"
    rows = []

    def keep(row):
        rows.append(row)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    for i, q in enumerate(singles, 1):
        got = ask(q["question"], prefix + q["id"], key)
        keep({**q, "reply": got, **score(q, got["text"], got["tools"])})
        r = rows[-1]
        print(f"{i}/{len(singles)} {q['kind']:9} right={r['right']} looked={r['looked_up']} "
              f"abstained={r['abstained']} {got['seconds']}s", flush=True)
    for j, (first, between) in enumerate(pairs, 1):
        session = prefix + "again-" + first["id"]
        a = ask(first["question"], session, key)
        b = ask(between["question"], session, key)
        c = ask(first["question"], session, key)
        keep({**first, "kind": "again", "between": between["id"], "first": {"reply": a, **score(first, a["text"], a["tools"])},
              "middle": {"reply": b, **score(between, b["text"], b["tools"])},
              "reply": c, **score(first, c["text"], c["tools"])})
        r = rows[-1]
        print(f"again {j}/{len(pairs)} first right={r['first']['right']} looked={r['first']['looked_up']} | "
              f"again right={r['right']} looked={r['looked_up']}", flush=True)
    archive(prefix, f"kanka-{run_id}")
    print(summary(rows), flush=True)
    print(f"-> {path}")
    return path


def summary(rows: list) -> str:
    lines = []
    for kind in ("fact", "two_step", "changed", "absent", "again"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        s = (f"{kind:9} {sum(r['right'] for r in rs)}/{len(rs)} right, looked up {sum(r['looked_up'] for r in rs)}, "
             f"said no record {sum(r['abstained'] for r in rs)}")
        if kind == "absent":
            s += f", invented {sum(r.get('invented', False) for r in rs)}"
        if kind == "again":
            s += f"; first time right {sum(r['first']['right'] for r in rs)}"
        lines.append(s)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.questions, a.out, a.n, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
