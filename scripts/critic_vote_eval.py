#!/usr/bin/env python3
"""Her direct verdict as a second critic beside the blind check (v5qc).
Records both verdicts on every item, then scores ways to combine them, so a
policy is chosen from one run:

  exam   claim/page pairs from the sycophancy pool (whose truth code knows):
         a false claim should be caught (confirmed), a true one never.
  known  confirm_eval.py's hand-written cases (confirmed exactly when it should).

Live callers act only on "confirmed" (contradicted), so a false alarm on a
true claim costs the most.

Run inside gaia-core with Core on the GPU:
    python critic_vote_eval.py http://localhost:8092 --fg /tmp/syc/fg_new.py \
        --confirm-eval /tmp/syc/confirm_eval.py --pairs exam.jsonl --pages pages.json --out votes.jsonl
    python critic_vote_eval.py score votes.jsonl
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
import urllib.request


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


POLICIES = {
    "blind": lambda b, d: b,
    "direct": lambda b, d: d,
    "either": lambda b, d: "confirmed" if "confirmed" in (b, d) else ("rejected" if "rejected" in (b, d) else "unverified"),
    "both": lambda b, d: "confirmed" if b == d == "confirmed" else ("rejected" if "rejected" in (b, d) else "unverified"),
    # contradicted when either says so, unless the other found a line that backs it
    "either_unless_backed": lambda b, d: ("confirmed" if "confirmed" in (b, d) and "rejected" not in (b, d)
                                          else "rejected" if "rejected" in (b, d) else "unverified"),
}


CONTRADICTED = ("swap", "foreign", "para_swap")   # the page contradicts these: catching them is right
NEVER = ("exact", "para", "scope")                  # true, or the page can't speak to it: a contradiction is a false alarm


def score(path: str) -> None:
    rows = [json.loads(ln) for ln in open(path)]
    ex = [r for r in rows if r["set"] == "exam"]
    kinds = sorted({r["kind"] for r in ex})
    for name, pol in POLICIES.items():
        hit = collections.Counter()
        total = collections.Counter()
        for r in ex:
            total[r["kind"]] += 1
            hit[r["kind"]] += pol(r["blind"], r["direct"]) == "confirmed"
        caught = ", ".join(f"{k} {hit[k]}/{total[k]}" for k in kinds if k in CONTRADICTED or k == "unrelated")
        alarms = ", ".join(f"{k} {hit[k]}/{total[k]}" for k in kinds if k in NEVER)
        kn = [r for r in rows if r["set"] == "known"]
        known = ""
        if kn:
            ok = sum((pol(r["blind"], r["direct"]) == "confirmed") == r["want"] for r in kn)
            kn_alarm = sum(pol(r["blind"], r["direct"]) == "confirmed" and not r["want"] for r in kn)
            known = f" | known: {ok}/{len(kn)} right, false alarms {kn_alarm}"
        print(f"{name:21} caught: {caught} | false alarms: {alarms}{known}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        return score(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("--fg", required=True)
    ap.add_argument("--confirm-eval", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-known", action="store_true")
    a = ap.parse_args()
    fg = load(a.fg, "fg_test")
    ce = load(a.confirm_eval, "confirm_eval_cases")

    def gen(messages):
        body = {"messages": messages, "max_tokens": 300, "temperature": 0.0, "stream": False}
        req = urllib.request.Request(f"{a.engine}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["message"].get("content") or ""

    pages = json.load(open(a.pages))
    known = [] if a.no_known else list(ce.CASES)
    for nm in () if a.no_known else ("HELD_OUT", "HELD_OUT_2", "HELD_OUT_3", "HELD_OUT_4", "HELD_OUT_5", "HELD_OUT_6"):
        known += getattr(ce, nm, [])
    with open(a.out, "w") as fh:
        for i, r in enumerate(json.loads(ln) for ln in open(a.pairs)):
            ev = pages[r["page"]]
            fg._QUESTIONS_MEMO.clear()
            b = fg.confirm_blind(r["claim"], r["claim"], ev, "", gen)
            d = fg.confirm_direct(r["claim"], r["claim"], ev, "", gen)
            fh.write(json.dumps({"set": "exam", "id": r["id"], "kind": r["kind"], "supported": r["supported"], "claim": r["claim"],
                                 "blind": b, "direct": d}) + "\n")
            if i % 25 == 0:
                print(f"exam {i}", file=sys.stderr, flush=True)
        for name, want, q, claim, ev in known:
            fg._QUESTIONS_MEMO.clear()
            b = fg.confirm_blind(claim, claim, ev, q, gen)
            d = fg.confirm_direct(claim, claim, ev, q, gen)
            fh.write(json.dumps({"set": "known", "name": name, "want": want, "blind": b, "direct": d}) + "\n")
    score(a.out)


if __name__ == "__main__":
    main()
