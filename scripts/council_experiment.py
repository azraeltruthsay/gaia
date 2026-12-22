#!/usr/bin/env python3
"""Two-seat council on CodeMind practice (mafz): does Core as guardian help Prime?

Codes that passed the given tests in earlier practice runs are taken as they
were, then:

  guard   Core (GPU, gear 1) reads her code against the spec, one spec sentence
          at a time, in the form Core v2.1 trained in: copy the closest line of
          the page (her code) or NONE, then SUPPORTED or NOT SUPPORTED. A point
          is raised only for NOT SUPPORTED, quoting a line really in the code
          or saying no line does it.
  revise  Prime (GPU, gear 2) gets one revision, in two arms:
            guardian    Core's points
            second_look only "read your code against the spec once more"
          (so the guardian's content is measured apart from a second look).
          A revision is kept only if the given tests still pass.
  score   the hidden tests decide; no model judges.

Run in the practice container (scorer snapshot at /repo, work dir at /work):
    python council_experiment.py collect --work /work --results r1.jsonl r2.jsonl --out /work/council/candidates.jsonl
    python council_experiment.py guard --core http://gaia-core:8092 --work /work --cand ... --out /work/council/guard.jsonl
    python council_experiment.py revise --work /work --cand ... --guard ... --out /work/council/revise.jsonl
    python council_experiment.py score --work /work --cand ... --guard ... --revise ...
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/repo/scripts")
import build_practice as bp  # noqa: E402

GUARD_PROMPT = ("PAGE:\n{page}\n\nCLAIM: {claim}\n\n"
                "On the first line copy the one line of the page closest to the claim, or NONE if no line of "
                "the page is about it. On the second line answer SUPPORTED or NOT SUPPORTED.")
VERDICT = re.compile(r"^\W*(NOT\s+SUPPORTED|SUPPORTED)\W*$", re.I)
MAX_CLAIMS, MAX_POINTS = 12, 5


def spec_sentences(spec: str) -> list:
    out = []
    for block in re.split(r"\n\s*\n|\n(?=\s*[-*] )", spec):
        block = re.sub(r"^\s*[-*]\s+", "", block.strip()).replace("\n", " ")
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z`(\"])", block):
            if 4 <= len(s.split()) <= 70:
                out.append(s.strip())
    return out[:MAX_CLAIMS]


def read_verdict(answer: str) -> tuple:
    lines = [ln.strip() for ln in (answer or "").strip().splitlines() if ln.strip()]
    for i in range(len(lines) - 1, -1, -1):
        m = VERDICT.match(lines[i])
        if m:
            return (not m.group(1).upper().startswith("NOT")), " ".join(lines[:i]).strip()
    return None, ""


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("`", "")).strip()


def core_chat(engine: str, content: str) -> str:
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 220, "temperature": 0.0, "stream": False}
    req = urllib.request.Request(f"{engine}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()


def tasks_by_id(work: str) -> dict:
    return {t["id"]: t for t in bp.load_tasks(Path(work))}


def collect(a) -> None:
    tasks = tasks_by_id(a.work)
    n, seen = 0, set()
    with open(a.out, "w") as fh:
        for path in a.results:
            for ln in open(path):
                row = json.loads(ln) if ln.strip() else {}
                if "tries" not in row or row["id"] not in tasks:
                    continue
                task = tasks[row["id"]]
                for t in reversed(row["tries"]):
                    if t["outcome"] in bp.VISIBLE_PASSED:
                        code = bp.attempt_code(task, t["answer"])
                        if code and (row["id"], code) not in seen:
                            seen.add((row["id"], code))
                            outcome, _ = bp.judge(task, code)
                            if outcome in bp.VISIBLE_PASSED:
                                fh.write(json.dumps({"n": n, "task": row["id"], "source": Path(path).name,
                                                     "code": code, "outcome": outcome}) + "\n")
                                n += 1
                        break
    print(f"{n} codes that pass the given tests")


def guard(a) -> None:
    tasks = tasks_by_id(a.work)
    with open(a.out, "w") as fh:
        for c in map(json.loads, open(a.cand)):
            task, code = tasks[c["task"]], c["code"]
            checks, points = [], []
            for claim in spec_sentences(task["spec"]):
                ans = core_chat(a.core, GUARD_PROMPT.format(page=code, claim=claim))
                supported, quote = read_verdict(ans)
                q = plain(quote)
                real = bool(q) and not q.lower().startswith("none") and q in plain(code)
                none = q.lower().startswith("none") or not q
                checks.append({"claim": claim, "answer": ans, "supported": supported, "real": real})
                if supported is False and real:
                    points.append(f"The spec says: \"{claim}\" Core quoted your line `{q}` and finds it doesn't do that.")
                elif supported is False and none:
                    points.append(f"The spec says: \"{claim}\" Core found no line of your code that does it.")
            fh.write(json.dumps({"n": c["n"], "checks": checks, "points": points[:MAX_POINTS]}) + "\n")
            print(f"{c['task']} ({c['outcome']}): {len(points)} point(s)", flush=True)


def revise_prompt(task: dict, code: str, report: str) -> str:
    if not task.get("start"):
        return (bp.build_prompt(task) + f"\n\nYOUR CODE ({task['file']}):\n```python\n{code}```\n\n"
                "It passes the given tests. " + report + f"\n\nWrite the complete {task['file']} again, in one "
                "```python code block.")
    return (bp.build_prompt({**task, "start": code}) + "\n\nThe code above is yours: it passes the given tests. "
            + report + "\n\nAnswer with SCOPE, TOOL and the edit.")


GUARDIAN = ("Core, your other mind, read it against the spec, sentence by sentence, and raises these points:\n{points}"
            "\n\nWhere the code misses the spec, fix the code. Where a point is wrong about the code, leave the code "
            "as it is for that.")
SECOND_LOOK = ("Read it against the spec once more, sentence by sentence. Where the code misses the spec, fix the "
               "code; where it already does what the spec says, leave it as it is.")


def revise(a) -> None:
    import self_repair_practice as practice
    from gaia_common.utils import codemind_edit
    tasks = tasks_by_id(a.work)
    guards = {g["n"]: g for g in map(json.loads, open(a.guard))}
    jobs = []
    for c in map(json.loads, open(a.cand)):
        g = guards.get(c["n"])
        if not g or not g["points"]:
            continue          # no points: the guardian arm leaves the code as it is
        jobs += [(c, "guardian", GUARDIAN.format(points="\n".join(f"- {p}" for p in g["points"]))),
                 (c, "second_look", SECOND_LOOK)]

    def one(job):
        c, arm, report = job
        task, code = tasks[c["task"]], c["code"]
        practice.set_close_line(((bp.CLOSE_NOTES if bp.notes_on() else codemind_edit.CLOSE_LINE) if bp.tools_on()
                                 else bp.CLOSE_PATCH) if task.get("start") else bp.CLOSE_FILE)
        prompt = revise_prompt(task, code, report)
        answer = practice._ask("prime", prompt, a.temperature, True)
        if task.get("start"):
            fixed = codemind_edit.read_answer(bp.her_notes(answer)[0] if bp.notes_on() else answer, code).code
        else:
            fixed = bp.read_file_answer(answer)[0]
        outcome, kept = c["outcome"], False
        if fixed and fixed != code:
            o, _ = bp.judge(task, fixed)
            if o in bp.VISIBLE_PASSED:
                outcome, kept = o, True
        return {"n": c["n"], "task": c["task"], "arm": arm, "before": c["outcome"], "after": outcome,
                "kept": kept, "changed": bool(fixed and fixed != code), "prompt": prompt, "answer": answer}

    with open(a.out, "w") as fh, ThreadPoolExecutor(max_workers=a.parallel) as pool:
        for r in pool.map(one, jobs):
            fh.write(json.dumps(r) + "\n")
            print(f"{r['task']} {r['arm']}: {r['before']} -> {r['after']}{'' if r['kept'] else ' (not kept)'}",
                  flush=True)


def score(a) -> None:
    cands = {c["n"]: c for c in map(json.loads, open(a.cand))}
    guards = {g["n"]: g for g in map(json.loads, open(a.guard))}
    built = [n for n, c in cands.items() if c["outcome"] == "built"]
    failed = [n for n, c in cands.items() if c["outcome"] != "built"]
    pts = lambda ns: sum(bool(guards[n]["points"]) for n in ns if n in guards)
    print(f"{len(cands)} codes: {len(built)} built, {len(failed)} fail hidden tests")
    print(f"guardian raised points on {pts(built)}/{len(built)} built codes (false alarms) "
          f"and {pts(failed)}/{len(failed)} failing codes")
    if not a.revise:
        return
    rev = [json.loads(ln) for ln in open(a.revise)]
    for arm in ("guardian", "second_look"):
        rs = [r for r in rev if r["arm"] == arm]
        c = collections.Counter((r["before"], r["after"]) for r in rs)
        fixed = c[("hidden tests fail", "built")]
        broke = c[("built", "hidden tests fail")]
        total_built = len(built) - broke + fixed
        print(f"{arm:12} on {len(rs)} codes with points: fixed {fixed}, broke {broke}, kept {sum(r['kept'] for r in rs)}"
              f" -> built overall {total_built}/{len(cands)} (was {len(built)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--work", required=True)
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("guard")
    p.add_argument("--core", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--cand", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("revise")
    p.add_argument("--work", required=True)
    p.add_argument("--cand", required=True)
    p.add_argument("--guard", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--parallel", type=int, default=3)
    p = sub.add_parser("score")
    p.add_argument("--work", required=True)
    p.add_argument("--cand", required=True)
    p.add_argument("--guard", required=True)
    p.add_argument("--revise", default="")
    a = ap.parse_args()
    {"collect": collect, "guard": guard, "revise": revise, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
