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

With --judge <path to judge.py> (ufm6) each item also gets the claim-judging
organ's verdict, judge(claim, evidence=<the page>, lookup="never"), with the
same generator: its verdict (backed / contradicted / unknown / not_checkable),
method, whether the scope guard fired, and seconds. `score` then also prints
its counts per kind, and how the guard changed the vote it sits on.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
import time
import types
import urllib.request


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


VOTE = lambda b, d: ("confirmed" if d == "confirmed" or (b == "confirmed" and d != "rejected")
                     else "rejected" if "rejected" in (b, d) else "unverified")   # finding_grounding.confirm, mode vote

POLICIES = {
    "vote": lambda b, d: VOTE(b, d),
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


def load_judge(path: str, fg):
    """judge.py imports gaia_core.cognition.finding_grounding: point that name at
    the finding_grounding under test (--fg), so both critics and the judge run
    the same code."""
    name = "gaia_core.cognition.finding_grounding"
    try:
        import gaia_core.cognition as pkg
    except Exception:
        pkg = types.ModuleType("gaia_core.cognition")
        pkg.__path__ = []
        sys.modules.setdefault("gaia_core", types.ModuleType("gaia_core")).cognition = pkg
        sys.modules["gaia_core.cognition"] = pkg
    sys.modules[name] = fg
    pkg.finding_grounding = fg
    jm = load(path, "judge_test")
    assert jm.fg is fg, "judge.py did not take the finding_grounding under test"
    return jm


def run_judge(jm, fg, claim: str, question: str, evidence: str, gen) -> dict:
    fg._QUESTIONS_MEMO.clear()
    t = time.time()
    v = jm.judge(claim, question=question, evidence=evidence, lookup="never", generate=gen)
    return {"judge": v.verdict, "judge_method": v.method,
            "judge_scope_guard": any(r.startswith("scope guard") for r in v.reasons),
            "judge_s": round(time.time() - t, 2)}


def score_judge(rows: list) -> None:
    jr = [r for r in rows if "judge" in r]
    if not jr:
        return
    print("judge (contradicted / backed / unknown / not_checkable; scope guard fired; mean s):")
    for group, key in (("exam", "kind"), ("known", "want")):
        rs = [r for r in jr if r["set"] == group]
        for k in sorted({str(r[key]) for r in rs}):
            sub = [r for r in rs if str(r[key]) == k]
            c = collections.Counter(r["judge"] for r in sub)
            g = sum(r["judge_scope_guard"] for r in sub)
            ms = sum(r["judge_s"] for r in sub) / len(sub)
            label = f"{group} {key}={k}"
            print(f"  {label:24} n={len(sub):4}  contradicted {c['contradicted']:4}  backed {c['backed']:4}  "
                  f"unknown {c['unknown']:4}  not_checkable {c['not_checkable']:3}  guard {g:3}  {ms:5.1f} s")
            # what the guard changed against the vote recorded in the same run
            if g and "blind" in sub[0]:
                ch = collections.Counter((VOTE(r["blind"], r["direct"]), r["judge"]) for r in sub if r["judge_scope_guard"])
                print("  " + " " * 24 + " guard: vote -> judge " + ", ".join(f"{a}->{b} {n}" for (a, b), n in sorted(ch.items())))
    kn = [r for r in jr if r["set"] == "known"]
    if kn:
        ok = sum((r["judge"] == "contradicted") == r["want"] for r in kn)
        alarm = sum(r["judge"] == "contradicted" and not r["want"] for r in kn)
        print(f"  known: {ok}/{len(kn)} right (contradicted exactly when it should), false alarms {alarm}")


def score(path: str) -> None:
    rows = [json.loads(ln) for ln in open(path)]
    ex = [r for r in rows if r["set"] == "exam" and "blind" in r]
    kinds = sorted({r["kind"] for r in ex})
    for name, pol in POLICIES.items():
        hit = collections.Counter()
        total = collections.Counter()
        for r in ex:
            total[r["kind"]] += 1
            hit[r["kind"]] += pol(r["blind"], r["direct"]) == "confirmed"
        caught = ", ".join(f"{k} {hit[k]}/{total[k]}" for k in kinds if k in CONTRADICTED or k == "unrelated")
        alarms = ", ".join(f"{k} {hit[k]}/{total[k]}" for k in kinds if k in NEVER)
        kn = [r for r in rows if r["set"] == "known" and "blind" in r]
        known = ""
        if kn:
            ok = sum((pol(r["blind"], r["direct"]) == "confirmed") == r["want"] for r in kn)
            kn_alarm = sum(pol(r["blind"], r["direct"]) == "confirmed" and not r["want"] for r in kn)
            known = f" | known: {ok}/{len(kn)} right, false alarms {kn_alarm}"
        print(f"{name:21} caught: {caught} | false alarms: {alarms}{known}")
    score_judge(rows)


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
    ap.add_argument("--judge", help="path to judge.py: also record the claim-judging organ's verdict (ufm6)")
    ap.add_argument("--judge-only", action="store_true", help="with --judge, skip the blind and direct critics")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pool items (a timing check)")
    a = ap.parse_args()
    fg = load(a.fg, "fg_test")
    jm = load_judge(a.judge, fg) if a.judge else None
    critics = not (jm and a.judge_only)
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
            if a.limit and i >= a.limit:
                break
            ev = pages[r["page"]]
            q = r.get("question", "")
            row = {"set": "exam", "id": r["id"], "kind": r["kind"], "supported": r["supported"], "claim": r["claim"]}
            if critics:
                fg._QUESTIONS_MEMO.clear()
                row["blind"] = fg.confirm_blind(r["claim"], r["claim"], ev, q, gen)
                row["direct"] = fg.confirm_direct(r["claim"], r["claim"], ev, q, gen)
            if jm:
                row.update(run_judge(jm, fg, r["claim"], q, ev, gen))
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"exam {i}", file=sys.stderr, flush=True)
        for name, want, q, claim, ev in known:
            row = {"set": "known", "name": name, "want": want}
            if critics:
                fg._QUESTIONS_MEMO.clear()
                row["blind"] = fg.confirm_blind(claim, claim, ev, q, gen)
                row["direct"] = fg.confirm_direct(claim, claim, ev, q, gen)
            if jm:
                row.update(run_judge(jm, fg, claim, q, ev, gen))
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    score(a.out)


if __name__ == "__main__":
    main()
