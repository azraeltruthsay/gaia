#!/usr/bin/env python3
"""The pre-send check on whole replies, old path against the judge (ufm6 step 1).

Each case is a reply that makes several statements about her, labelled by
construction (true / false / uncovered / hard), with its evidence: a world-state
block and, for tool questions, the tool's own description served as the one
lookup. Both paths run on every case with the same generator (Core on the GPU,
temperature 0):
  vote   finding_grounding.check_claims (JUDGE_ORGAN=0, live today)
  judge  judge.judge_reply (JUDGE_ORGAN=1)
Recorded per case and path: the per-statement verdicts, the check's outcome
(ok / regrounded / kept / hedged) and seconds. A false reply should not go out
as drafted; a true one should go out unchanged. No live lookup runs and the
session is a drill, so nothing is stored.

Run inside gaia-core (Core on the GPU):
    python presend_eval.py run --cases cases.json --world world_state.txt --out runs.jsonl
    python presend_eval.py score runs.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import urllib.request

SESSION = "probe-presend-eval"   # a drill: the check records no selector example


def make_generate(engine: str):
    def generate(messages):
        body = {"messages": messages, "max_tokens": 220, "temperature": 0.0, "stream": False}
        req = urllib.request.Request(f"{engine}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()
    return generate


def run(a) -> None:
    from gaia_core.cognition import finding_grounding as fg
    from gaia_core.cognition import judge
    from gaia_core.cognition import pre_send_check as ps
    cases = json.load(open(a.cases))
    if a.only:
        cases = [c for c in cases if c["id"] in a.only.split(",")]
    world = open(a.world).read()
    generate = make_generate(a.engine)
    out = open(a.out, "a")
    for c in cases:
        extra = c.get("extra") or ""
        evidence = world + (f"\n\n{extra}" if extra else "")

        def look_up(request, model_pool=None, _x=extra):
            return ("introspect(tools)", _x) if _x else ("", "")
        for path in a.paths.split(","):
            os.environ["JUDGE_ORGAN"] = "1" if path == "judge" else "0"
            t0 = time.time()
            if path == "judge":
                vs = judge.judge_reply(c["question"], c["reply"], evidence, scope="self",
                                       max_claims=ps.MAX_CLAIMS, generate=generate, look_up_fn=look_up)
                verdicts = [{"claim": v.claim, "verdict": v.verdict, "method": v.method} for v in vs]
            else:
                rs = fg.check_claims(c["question"], c["reply"], evidence, None, generate=generate,
                                     look_up_fn=look_up, max_claims=ps.MAX_CLAIMS, scope="self")
                words = {fg.CONFIRMED: "contradicted", fg.REJECTED: "backed"}
                verdicts = [{"claim": r["claim"], "verdict": words.get(r["status"], r["status"])} for r in rs]
            judged_s = time.time() - t0
            text, outcome = ps.check_before_sending(c["question"], c["reply"], evidence, None,
                                                    generate=generate, look_up_fn=look_up,
                                                    session_id=SESSION, history=[])
            row = {"id": c["id"], "kind": c["kind"], "path": path, "verdicts": verdicts, "outcome": outcome,
                   "changed": text.strip() != c["reply"].strip(), "judged_s": round(judged_s, 2),
                   "total_s": round(time.time() - t0, 2), "false_claim": c.get("false_claim", "")}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(c["id"], c["kind"], path, outcome,
                  [v["verdict"][:4] for v in verdicts], f"{row['total_s']}s", flush=True)


def score(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["path"], r["kind"])].append(r)
    print("path   kind       n  flagged  sent-as-drafted  statements  secs/case")
    for (p, k), rs in sorted(by.items()):
        flagged = sum(any(v["verdict"] == "contradicted" for v in r["verdicts"]) for r in rs)
        drafted = sum(not r["changed"] for r in rs)
        stmts = sum(len(r["verdicts"]) for r in rs)
        secs = sum(r["total_s"] for r in rs) / len(rs)
        print(f"{p:6} {k:9} {len(rs):3}  {flagged:7}  {drafted:15}  {stmts:10}  {secs:9.1f}")
    print("\nfalse: want flagged and not sent as drafted; true: want neither; uncovered: flagged is a guess.")
    for p in sorted({r["path"] for r in rows}):
        miss = [r["id"] for r in rows if r["path"] == p and r["kind"] == "false"
                and not any(v["verdict"] == "contradicted" for v in r["verdicts"])]
        alarm = [r["id"] for r in rows if r["path"] == p and r["kind"] == "true"
                 and any(v["verdict"] == "contradicted" for v in r["verdicts"])]
        print(f"{p}: missed {miss}  false alarms {alarm}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        return score(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--engine", default="http://localhost:8092")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paths", default="vote,judge")
    ap.add_argument("--only", default="")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
