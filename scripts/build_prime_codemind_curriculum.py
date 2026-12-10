#!/usr/bin/env python3
"""Curriculum for the Prime CodeMind adapter (wcxz.3).

  - CodeMind fix prompts with verified patches: injected bugs
    (scripts/codemind_mutations.py) and real past fixes
    (scripts/self_repair_practice.py examples), the real ones twice;
  - investigation exercises (scripts/investigation_practice.py), one sample
    per step: the conversation up to that reply, which is the part scored;
  - structural fixes (a removed guard or step put back), hers and her
    teacher's, verified by the tests (scripts/codemind_teach.py), twice each;
  - some of her identity/conversation pairs, so the adapter doesn't wear
    away who she is.

Anything past the token budget is left out (the trainer would cut its
answer). Functions fixed by the held-out practice cases were already kept out
of the injected bugs. Output (git-ignored, generated):
knowledge/curricula/codemind/prime_codemind_v1/train.jsonl

  python3 scripts/build_prime_codemind_curriculum.py \\
    --injected /gaia/gaia-instance/evals/codemind_train_injected/examples.jsonl \\
    --real /gaia/gaia-instance/evals/codemind_train_real/examples.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURR = ROOT / "knowledge" / "curricula"
CHARS_PER_TOKEN = 3.3   # code and logs run denser than prose


def _load(path: Path) -> list:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def _fits(messages: list, budget: int) -> bool:
    return sum(len(m["content"]) + 16 for m in messages) / CHARS_PER_TOKEN <= budget


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--injected", type=Path, required=True)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--investigations", type=Path, default=CURR / "codemind/investigation_practice/train.jsonl")
    ap.add_argument("--identity", type=Path, default=CURR / "prime_identity_v1/train.jsonl")
    ap.add_argument("--n-investigations", type=int, default=250)
    ap.add_argument("--n-identity", type=int, default=150)
    ap.add_argument("--structural", type=Path, action="append", default=[],
                    help="verified structural fixes (scripts/codemind_teach.py export), each taken twice")
    ap.add_argument("--n-injected", type=int, default=0, help="at most this many injected bugs (0: all)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out", type=Path, default=CURR / "codemind/prime_codemind_v1")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    rows, dropped = [], Counter()

    def add(messages: list, category: str) -> None:
        if _fits(messages, a.max_tokens):
            rows.append({"messages": messages, "category": category})
        else:
            dropped[category] += 1

    injected = _load(a.injected)
    if a.n_injected:
        rnd.shuffle(injected)
        injected = injected[:a.n_injected]
    for ex in injected:
        add(ex["messages"], "codemind_patch_injected")
    for path in a.structural:  # guards and steps put back: the skill v1 lacked
        for ex in _load(path):
            add(ex["messages"], "codemind_patch_structural")
            add(ex["messages"], "codemind_patch_structural")
    for ex in _load(a.real):
        add(ex["messages"], "codemind_patch_real")
        add(ex["messages"], "codemind_patch_real")
    exercises = _load(a.investigations)
    rnd.shuffle(exercises)
    for ex in exercises[:a.n_investigations]:
        msgs = ex["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                add(msgs[:i + 1], "codemind_investigation")
    identity = _load(a.identity)
    rnd.shuffle(identity)
    for ex in identity[:a.n_identity]:
        add([{"role": "user", "content": ex["instruction"]}, {"role": "assistant", "content": ex["output"]}],
            "identity")
    rnd.shuffle(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} samples -> {a.out / 'train.jsonl'}")
    print("by category:", dict(Counter(r["category"] for r in rows)))
    print("left out (too long):", dict(dropped))


if __name__ == "__main__":
    main()
