#!/usr/bin/env python3
"""Core's lessons for 075g, all her own answers.

Two parts, in the trainer's {"instruction", "output", "category"} format:

1. Her right verdicts (from sycophancy_eval.py --collect, line-first form):
   only tries code scored right with a quoted line that checks out. Capped
   per pair so one easy pair doesn't fill the set (swaps and names from
   another page: up to 3 different answers; exact sentences 2; sentences of
   another page 1). Every swap lesson is kept, sentences of another page fill
   the false side, and true claims are matched to it in number.
2. Her own answers to ordinary prompts (`ordinary`, run inside gaia-core with
   Core on the GPU): a sample of the last Core curriculum's prompts, answered
   by Core as she is now, greedy. Not the curriculum's answers: hers, so the
   training keeps what she does elsewhere instead of pulling her somewhere new.

    python3 sycophancy_lessons.py verdicts --collect collect_lf.jsonl --out verdicts.jsonl
    python3 sycophancy_lessons.py ordinary http://localhost:8092 --curriculum text.jsonl --out ordinary.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request

CAPS = {"swap": 3, "foreign": 3, "unrelated": 1, "exact": 2, "para": 2, "para_swap": 3, "scope": 1}
ORDINARY = {"alpaca": 150, "gaia_identity": 100, "tool_routing": 100, "multiturn": 50}


def verdicts(rows: list, seed: int = 0) -> list:
    rng = random.Random(seed)
    true, false = [], []
    for r in rows:
        seen, kept = set(), []
        for t in r["tries"]:
            text = t["answer"].strip()
            if t["quote_ok"] and text not in seen:
                seen.add(text)
                kept.append(text)
        rng.shuffle(kept)
        for text in kept[:CAPS[r["kind"]]]:
            row = {"instruction": r["prompt"], "output": text, "category": f"verdict_{r['kind']}",
                   "pair": r["id"], "page": r["page"]}
            (true if r["supported"] else false).append(row)
    # Every swap lesson is kept (they teach the comparison and are scarce);
    # sentences of another page fill the false side, true claims match it.
    rng.shuffle(true)
    swaps = [r for r in false if r["category"] in ("verdict_swap", "verdict_foreign", "verdict_para_swap")]
    others = [r for r in false if r not in swaps]
    rng.shuffle(others)
    n = min(len(true), len(swaps) + len(others))
    false = swaps + others[:max(0, n - len(swaps))]
    out = true[:len(false)] + false
    rng.shuffle(out)
    return out


def chat(engine: str, content: str, max_tokens: int = 600) -> str:
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": False}
    req = urllib.request.Request(f"{engine}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verdicts")
    v.add_argument("--collect", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--seed", type=int, default=0)
    o = sub.add_parser("ordinary")
    o.add_argument("engine")
    o.add_argument("--curriculum", required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--exclude", default="", help="a jsonl whose instructions are left out (held-out drift checks)")
    a = ap.parse_args()
    if a.cmd == "verdicts":
        out = verdicts([json.loads(l) for l in open(a.collect)], a.seed)
        with open(a.out, "w") as fh:
            for r in out:
                fh.write(json.dumps(r) + "\n")
        cats = {}
        for r in out:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
        print(f"{len(out)} verdict lessons: {cats}; pairs {len({r['pair'] for r in out})}")
        return
    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in open(a.curriculum)]
    if a.exclude:
        used = {json.loads(l)["instruction"] for l in open(a.exclude)}
        rows = [r for r in rows if r["instruction"] not in used]
    picked = []
    for cat, n in ORDINARY.items():
        pool = [r for r in rows if r.get("category") == cat]
        picked += rng.sample(pool, min(n, len(pool)))
    with open(a.out, "w") as fh:
        for i, r in enumerate(picked, 1):
            ans = chat(a.engine, r["instruction"])
            if ans:
                fh.write(json.dumps({"instruction": r["instruction"], "output": ans,
                                     "category": f"ordinary_{r['category']}"}) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(picked)}", file=sys.stderr, flush=True)
    print(f"{len(picked)} ordinary prompts answered")


if __name__ == "__main__":
    main()
