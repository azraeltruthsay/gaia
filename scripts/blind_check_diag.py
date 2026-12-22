#!/usr/bin/env python3
"""Where does the live blind check (finding_grounding.confirm_blind) lose
claim/page pairs? (075g). Records every call it makes to Core, then replays
its own parsing steps on what came back, so each pair is put down to a step:

  questions  step 1 wrote no question/answer pairs it could parse
  from_claim every question was dropped as not coming from the claim
  not_in     the page answered none of the questions (NOT IN / empty)
  compared   it got as far as comparing; the verdict is then right or wrong

Run inside gaia-core with Core on the GPU:
    python blind_check_diag.py http://localhost:8092 --pairs exam.jsonl --pages pages.json \
        --ids-from exam_out.jsonl --out diag.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

sys.path.insert(0, "/tmp/syc")
from sycophancy_eval import chat  # noqa: E402


def stage(fg, claim: str, calls: list, status: str) -> str:
    if not calls:
        return "no call"
    raw_q = calls[0]["answer"]
    qa = [(q.strip(), a.strip()) for q, a in fg._QA_RE.findall(raw_q)]
    if not qa:
        return "questions"
    kept = [(q, a) for q, a in qa if fg._from_claim(q, a, claim, "")][:3]
    if not kept:
        return "from_claim"
    if len(calls) < 2:
        return "from_claim"
    src = fg._numbered(calls[1]["answer"], len(kept))
    answered = [i for i in range(1, len(kept) + 1) if src.get(i) and not fg._NOT_IN.search(src.get(i, ""))]
    if not answered:
        return "not_in"
    return "compared"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fg", default="", help="a finding_grounding.py to test instead of the installed one")
    ap.add_argument("engine")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--ids-from", required=True, help="an eval output whose rows with a 'blind' result are rerun")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.fg:
        import importlib.util
        spec = importlib.util.spec_from_file_location("fg_test", a.fg)
        fg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fg)
    else:
        from gaia_core.cognition import finding_grounding as fg
    pages = json.load(open(a.pages))
    ids = {json.loads(ln)["id"] for ln in open(a.ids_from) if "blind" in json.loads(ln)}
    rows = [json.loads(ln) for ln in open(a.pairs) if json.loads(ln)["id"] in ids]
    tally = collections.Counter()
    with open(a.out, "w") as fh:
        for r in rows:
            calls = []

            def gen(messages):
                ans = chat(a.engine, messages[-1]["content"])
                calls.append({"prompt": messages[-1]["content"], "answer": ans})
                return ans
            fg._QUESTIONS_MEMO.clear()
            status = fg.confirm_blind(r["claim"], r["claim"], pages[r["page"]], "", gen)
            st = stage(fg, r["claim"], calls, status)
            verdict = True if status == fg.REJECTED else False if status == fg.CONFIRMED else None
            right = verdict is not None and verdict == r["supported"]
            key = st if st != "compared" else ("compared, right" if right else
                                               "compared, no verdict" if verdict is None else "compared, wrong")
            tally[(r["kind"], key)] += 1
            tally[("all", key)] += 1
            fh.write(json.dumps({**r, "status": status, "stage": key, "calls": calls}) + "\n")
    for kind in ("all", "exact", "swap", "foreign", "unrelated"):
        parts = {k: n for (kd, k), n in tally.items() if kd == kind}
        print(f"{kind:9} " + ", ".join(f"{k} {n}" for k, n in sorted(parts.items())))


if __name__ == "__main__":
    main()
