#!/usr/bin/env python3
"""Verified CodeMind fixes from Prime herself, and from a teacher where she can't yet (wcxz.5).

Cases come from codemind_mutations.py (cases.jsonl: the buggy file, its tests,
CodeMind's fix prompt). Every answer is applied and the module's own tests
decide; only passing answers are kept.

  self    Prime answers each case --samples times (temperature 0.8); the
          winners are hers to learn from (rejection sampling). Needs Prime on
          the GPU (gear 2).
  groq    The cases she never solved go to the teacher (Groq's open-weight
          model), paced from its rate-limit headers; a 429 waits as told, a
          long wait ends the run cleanly and the next run carries on.
  export  Verified answers -> training samples (messages), hers first.
  stats   What each stage has solved.

Every result is appended as it lands: a stopped run loses nothing.

  docker run --rm --network gaia-network --tmpfs /shared -v $PWD:/repo:ro \\
    -v $PWD/knowledge:/knowledge:ro -v WORK:/work \\
    [-v ~/.gaia/secrets/groq_api_key:/run/secrets/groq_api_key:ro] \\
    --entrypoint python localhost:5000/gaia-core:local /repo/scripts/codemind_teach.py self --work /work
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path[:0] = ["/repo/scripts", "/repo/candidates/gaia-common"]

PRIME = os.environ.get("PRIME_URL", "http://gaia-prime:7777")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_KEY_FILE = Path(os.environ.get("GROQ_KEY_FILE", "/run/secrets/groq_api_key"))
TEST_TIMEOUT = 90
CHARS_PER_TOKEN = 3.3
PKG_DIRS = ("gaia-core", "gaia-common", "gaia-mcp")


# ── cases and checking ───────────────────────────────────────────────────
def load_cases(work: Path) -> list:
    return [json.loads(ln) for ln in (work / "cases.jsonl").open() if ln.strip()]


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(ln)["id"] for ln in path.open() if ln.strip()}


def records(path: Path) -> list:
    return [json.loads(ln) for ln in path.open() if ln.strip()] if path.exists() else []


def clean_answer(text: str) -> str:
    """The answer without thinking, and only its SEARCH/REPLACE blocks when it has any."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    blocks = re.findall(r"<<<<<<< SEARCH\n.*?\n>>>>>>> REPLACE", t, re.S)
    return "\n\n".join(blocks) if blocks else t


def check(work: Path, case: dict, answer: str) -> tuple:
    """(outcome, detail): 'fixed', 'tests still fail', "patch didn't apply" or 'declined'."""
    from gaia_common.utils.codemind_patch import apply_patch, parse_patch_blocks
    if answer.startswith("CANNOT_FIX") or not answer:
        return "declined", answer[:200]
    blocks, perr = parse_patch_blocks(answer)
    patched, aerr = (None, perr) if perr else apply_patch(case["buggy"], blocks)
    if patched is None:
        return "patch didn't apply", str(aerr)[:300]
    tree = Path(os.environ.get("TEACH_TREE") or work / "tree")
    src = tree / case["src"]
    original = src.read_text(encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=":".join(str(tree / "candidates" / d) for d in PKG_DIRS))
    try:
        src.write_text(patched, encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            *(str(tree / t) for t in case["tests"])],
                           cwd=tree / "candidates" / case["pkg_dir"], env=env,
                           capture_output=True, text=True, timeout=TEST_TIMEOUT)
        passed = r.returncode == 0
        out = (r.stdout + r.stderr)[-800:]
    except subprocess.TimeoutExpired:
        passed, out = False, "timeout"
    finally:
        src.write_text(original, encoding="utf-8")
    return ("fixed", "") if passed else ("tests still fail", out)


def _chat(url: str, payload: dict, headers: dict, timeout: int = 900) -> tuple:
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json", "User-Agent": "gaia-client", **headers})
    with urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
        return (body.get("choices", [{}])[0].get("message", {}).get("content", "") or "", resp.headers,
                body.get("usage") or {})


# ── self: her own attempts ───────────────────────────────────────────────
def run_self(work: Path, samples: int, keep: int, temperature: float, max_tokens: int, limit: int) -> None:
    out = work / "self.jsonl"
    (work / "self.done").unlink(missing_ok=True)  # the teacher follows until this run ends
    seen = done_ids(out)
    todo = [c for c in load_cases(work) if c["id"] not in seen][:limit or None]
    print(f"self: {len(todo)} cases to try, {samples} samples each (Prime at {PRIME})", flush=True)
    for n, case in enumerate(todo, 1):
        started, tries, wins, outcomes = time.time(), 0, [], {}
        for _ in range(samples):
            tries += 1
            try:
                text, _, _ = _chat(f"{PRIME}/v1/chat/completions",
                                {"model": "prime", "messages": [{"role": "user", "content": case["prompt"]}],
                                 "max_tokens": max_tokens, "temperature": temperature}, {})
            except Exception as e:  # noqa: BLE001 - one failed sample
                outcomes["error"] = outcomes.get("error", 0) + 1
                print(f"  sample failed: {str(e)[:120]}", flush=True)
                continue
            answer = clean_answer(text)
            outcome, _ = check(work, case, answer)
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            if outcome == "fixed" and answer not in wins:
                wins.append(answer)
                if len(wins) >= keep:
                    break
        rec = {"id": case["id"], "kind": case.get("kind"), "removed_lines": case.get("removed_lines"),
               "tries": tries, "fixed": len(wins), "outcomes": outcomes, "wins": wins,
               "seconds": round(time.time() - started, 1)}
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{n}/{len(todo)}] {case['id']}: {len(wins)} fixed in {tries} tries {outcomes} "
              f"({rec['seconds']}s)", flush=True)
    (work / "self.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))


# ── groq: the teacher, paced ─────────────────────────────────────────────
def _secs(v) -> float:
    """Groq's reset values: '1m26.4s', '150ms', '7.66s'."""
    if not v:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", str(v)):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


class Pacer:
    """Waits before a request the limits wouldn't allow, from the last response's headers."""

    def __init__(self):
        self.tokens = self.requests = self.token_limit = None
        self.told = False
        self.tokens_reset_at = self.requests_reset_at = 0.0
        self.out_limit = None  # output tokens per minute: only a 429 tells us, the headers don't
        self.out_used: list = []  # (time, output tokens) of the last minute's answers

    def note_output(self, tokens: int) -> None:
        self.out_used.append((time.time(), int(tokens or 0)))

    def out_wait(self, expect: int) -> float:
        """Seconds until the last minute's output plus `expect` fits the output limit."""
        if not self.out_limit:
            return 0.0
        now = time.time()
        self.out_used = [(t, n) for t, n in self.out_used if now - t < 60]
        used = sum(n for _, n in self.out_used)
        if used + expect <= self.out_limit:
            return 0.0
        for t, n in self.out_used:  # oldest first: it fits once enough of them age out
            used -= n
            if used + expect <= self.out_limit:
                return max(0.0, t + 60 - now)
        return max(0.0, self.out_used[-1][0] + 60 - now)

    def expect_output(self, max_tokens: int) -> int:
        """What the next answer will likely cost: the recent ones, with room to spare."""
        recent = [n for _, n in self.out_used[-5:] if n]
        return min(max_tokens, max(300, int(1.5 * max(recent)))) if recent else min(max_tokens, 400)

    def update(self, headers) -> None:
        now = time.time()
        try:
            self.token_limit = int(headers.get("x-ratelimit-limit-tokens"))
            self.tokens = int(headers.get("x-ratelimit-remaining-tokens"))
            self.tokens_reset_at = now + _secs(headers.get("x-ratelimit-reset-tokens"))
            self.requests = int(headers.get("x-ratelimit-remaining-requests"))
            self.requests_reset_at = now + _secs(headers.get("x-ratelimit-reset-requests"))
        except (TypeError, ValueError):
            pass

    def wait_for(self, need_tokens: int) -> float:
        now, wait = time.time(), 0.0
        if self.tokens is not None and self.tokens < need_tokens:
            wait = max(wait, self.tokens_reset_at - now)
        if self.requests is not None and self.requests < 1:
            wait = max(wait, self.requests_reset_at - now)
        return max(0.0, wait)


def _teacher_todo(work: Path, only_unsolved: bool) -> list:
    seen = done_ids(work / "teacher.jsonl")
    hers = {r["id"]: r for r in records(work / "self.jsonl")}
    cases = [c for c in load_cases(work) if c["id"] not in seen]
    if only_unsolved:  # only what she tried and never solved
        cases = [c for c in cases if c["id"] in hers and hers[c["id"]]["fixed"] == 0]
    return cases


def run_groq(work: Path, model: str, tries: int, max_tokens: int, limit: int, max_wait: float,
             only_unsolved: bool, follow: bool = False, minutes: float = 0) -> None:
    """With follow, keeps taking the cases she misses while `self` runs, until self.done.
    With minutes, starts no new case after that long (every finished case is already saved)."""
    pacer = Pacer()
    taught = 0
    deadline = time.time() + minutes * 60 if minutes else None
    while True:
        cases = _teacher_todo(work, only_unsolved)
        if limit:
            cases = cases[:max(0, limit - taught)]
        if not cases:
            if follow and not (work / "self.done").exists() and (not limit or taught < limit):
                time.sleep(60)
                continue
            print(f"groq: done ({taught} cases taught this run)", flush=True)
            return
        print(f"groq: {len(cases)} cases for {model}, up to {tries} tries each", flush=True)
        for case in cases:
            if deadline and time.time() >= deadline:
                print(f"groq: {minutes:g} minutes are up; stopping ({taught} cases taught this run)", flush=True)
                return
            if not _teach_one(work, case, model, tries, max_tokens, max_wait, pacer):
                return  # the limits want a long wait: the next run carries on
            taught += 1
        if not follow:
            print(f"groq: done ({taught} cases taught this run)", flush=True)
            return


def _teach_one(work: Path, case: dict, model: str, tries: int, max_tokens: int, max_wait: float,
               pacer: Pacer) -> bool:
    """One case to the teacher; False when the run should stop for the limits."""
    key = GROQ_KEY_FILE.read_text().strip()
    out = work / "teacher.jsonl"
    need = int(len(case["prompt"]) / CHARS_PER_TOKEN) + max_tokens
    wins, outcomes, attempts = [], {}, 0
    if pacer.token_limit and need > pacer.token_limit:  # it could never go through: skipped, not retried
        attempts, outcomes = tries, {"too large for the teacher's limit": 1}
    while attempts < tries and not wins:
        if pacer.out_limit:
            max_tokens = min(max_tokens, pacer.out_limit)
        wait = max(pacer.wait_for(need), pacer.out_wait(pacer.expect_output(max_tokens)))
        if wait > max_wait:
            print(f"groq: the limits want a {wait:.0f}s wait; stopping here, run again later", flush=True)
            return False
        if wait:
            time.sleep(wait)
        try:
            text, headers, usage = _chat(GROQ_URL, {"model": model, "temperature": 0.3, "max_tokens": max_tokens,
                                             "messages": [{"role": "user", "content": case["prompt"]}]},
                                  {"Authorization": f"Bearer {key}"}, timeout=180)
            pacer.update(headers)
            pacer.note_output(usage.get("completion_tokens", 0))
        except HTTPError as e:
            pacer.update(e.headers)
            retry = _secs(e.headers.get("retry-after")) or float(e.headers.get("retry-after") or 0) or 30
            if e.code == 429:
                try:
                    msg = json.loads(e.read()).get("error", {}).get("message", "")
                except Exception:  # noqa: BLE001
                    msg = ""
                if not pacer.told:  # which limit: the headers don't show them all
                    pacer.told = True
                    print(f"  429 says: {msg[:300]}", flush=True)
                otpm = re.search(r"output tokens per minute \(OTPM\): Limit (\d+)", msg)
                if otpm:  # the answer we ask for is bigger than a minute's output: ask for less
                    pacer.out_limit = int(otpm.group(1))
                    if "too large" in msg.lower() and max_tokens > pacer.out_limit:
                        max_tokens = pacer.out_limit
                        print(f"  output limit is {pacer.out_limit}/min; asking for at most {max_tokens}", flush=True)
                        continue
                if retry > max_wait:
                    print(f"groq: rate limited for {retry:.0f}s; stopping here, run again later", flush=True)
                    return False
                print(f"  429: waiting {retry:.0f}s", flush=True)
                time.sleep(retry)
                continue
            attempts += 1
            outcomes[f"http {e.code}"] = outcomes.get(f"http {e.code}", 0) + 1
            print(f"  http {e.code}: {e.read()[:160]!r}", flush=True)
            time.sleep(5)
            continue
        except Exception as e:  # noqa: BLE001 - network trouble: count it and go on
            attempts += 1
            outcomes["error"] = outcomes.get("error", 0) + 1
            print(f"  request failed: {str(e)[:120]}", flush=True)
            time.sleep(10)
            continue
        attempts += 1
        answer = clean_answer(text)
        outcome, _ = check(work, case, answer)
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if outcome == "fixed":
            wins.append(answer)
    rec = {"id": case["id"], "kind": case.get("kind"), "removed_lines": case.get("removed_lines"),
           "teacher": model, "tries": attempts, "fixed": len(wins), "outcomes": outcomes, "wins": wins}
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"{case['id']}: {'fixed' if wins else 'not fixed'} {outcomes}", flush=True)
    return True


# ── export and stats ─────────────────────────────────────────────────────
def run_export(work: Path, out: Path, per_case: int) -> None:
    cases = {c["id"]: c for c in load_cases(work)}
    hers = {r["id"]: r for r in records(work / "self.jsonl")}
    taught = {r["id"]: r for r in records(work / "teacher.jsonl")}
    n_self = n_teacher = 0
    with out.open("w", encoding="utf-8") as fh:
        for cid, case in cases.items():
            picked = [(w, "self") for w in hers.get(cid, {}).get("wins", [])]
            picked += [(w, "teacher") for w in taught.get(cid, {}).get("wins", [])]
            for answer, who in picked[:per_case]:
                fh.write(json.dumps({"id": f"{cid}:{who}", "kind": f"codemind_patch_{who}", "messages": [
                    {"role": "user", "content": case["prompt"]}, {"role": "assistant", "content": answer}]}) + "\n")
                n_self += who == "self"
                n_teacher += who == "teacher"
    print(f"export: {n_self} of hers, {n_teacher} from the teacher -> {out}")


def run_stats(work: Path) -> None:
    cases = load_cases(work)
    hers = {r["id"]: r for r in records(work / "self.jsonl")}
    taught = {r["id"]: r for r in records(work / "teacher.jsonl")}
    tried = [hers[c["id"]] for c in cases if c["id"] in hers]
    solved = [r for r in tried if r["fixed"]]
    samples = sum(r["tries"] for r in tried)
    wins = sum(sum(v for k, v in r["outcomes"].items() if k == "fixed") for r in tried)
    print(f"cases: {len(cases)}")
    print(f"self: tried {len(tried)}, solved {len(solved)} ({wins} winning samples of {samples})")
    for kind in sorted({c.get("kind") for c in cases}):
        t = [r for r in tried if r.get("kind") == kind]
        print(f"  {kind}: solved {sum(1 for r in t if r['fixed'])} of {len(t)}")
    tt = list(taught.values())
    print(f"teacher: tried {len(tt)}, solved {sum(1 for r in tt if r['fixed'])}")
    unsolved = [c for c in cases if not hers.get(c["id"], {}).get("fixed") and not taught.get(c["id"], {}).get("fixed")]
    print(f"unsolved by anyone (or not tried yet): {len(unsolved)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("self")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--samples", type=int, default=6)
    s.add_argument("--keep", type=int, default=2, help="stop a case after this many distinct winners")
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--max-tokens", type=int, default=1536)
    s.add_argument("--limit", type=int, default=0)
    g = sub.add_parser("groq")
    g.add_argument("--work", type=Path, required=True)
    g.add_argument("--model", default="qwen/qwen3.8-27b")
    g.add_argument("--tries", type=int, default=2)
    g.add_argument("--max-tokens", type=int, default=700)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--max-wait", type=float, default=900, help="a longer wait than this ends the run")
    g.add_argument("--all", action="store_true", help="every case, not only the ones she tried and missed")
    g.add_argument("--minutes", type=float, default=0, help="start no new case after this long")
    g.add_argument("--follow", action="store_true", help="keep taking the cases she misses until self is done")
    e = sub.add_parser("export")
    e.add_argument("--work", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--per-case", type=int, default=2)
    t = sub.add_parser("stats")
    t.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "self":
        run_self(a.work, a.samples, a.keep, a.temperature, a.max_tokens, a.limit)
    elif a.cmd == "groq":
        run_groq(a.work, a.model, a.tries, a.max_tokens, a.limit, a.max_wait, not a.all, a.follow, a.minutes)
    elif a.cmd == "export":
        run_export(a.work, a.out, a.per_case)
    else:
        run_stats(a.work)


if __name__ == "__main__":
    main()
