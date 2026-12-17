#!/usr/bin/env python3
"""Text gate: how closely a model build answers like its full-precision self (995m.2).

Text matters most (Azrael, 2026-12-17), so a new build of a mind (another
quantization, another engine path) is checked on text first: the same fixed
prompts, greedy, against the full-precision model's answers.

    # answers from a GGUF through gaia_cpp (inside a container with the engine):
    text_gate.py gguf /models/x-BF16.gguf --ngl 24 --out bf16.json
    text_gate.py gguf /models/x-Q6_K.gguf --ngl 99 --out q6k.json
    # answers from a transformers checkpoint (e.g. Prime's NF4 torch weights):
    text_gate.py hf /models/prime-nf4 --out nf4.json
    # answers from a running engine's raw /v1/completions (gaia_cpp engines):
    text_gate.py engine http://gaia-prime:7777 --out x.json
    # compare with the reference:
    text_gate.py compare bf16.json q6k.json nf4.json

Greedy decoding: after the first token two builds disagree on, their answers
part ways, so "agrees up to" (the shared start, as a share of the reference
answer) says more than a word count. Exact matches are counted too.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request

PROMPTS = [
    # reasoning
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. When does it arrive?",
    "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Explain briefly.",
    "I have 3 apples, eat one, then buy twice as many as I have left. How many do I have?",
    "Which is heavier, a kilogram of feathers or a kilogram of iron? Why?",
    "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. What does the ball cost?",
    "List three ways to tell whether a coin is fair, in one sentence each.",
    "What is the next number: 2, 6, 12, 20, 30, ...? Explain the rule.",
    "Sort these by size, smallest first: a grape, a bus, a house cat, a coin.",
    # code
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.",
    "In Python, what is the difference between a list and a tuple? Give one example of each.",
    "Write a Python function that merges two sorted lists into one sorted list.",
    "What does this Python print, and why? x = [1, 2, 3]; y = x; y.append(4); print(x)",
    "Write a Python function that counts how often each word appears in a text, ignoring case.",
    "Explain what a race condition is, with a short example.",
    "Write a Python class Stack with push, pop and is_empty methods.",
    "Write a regular expression that matches a date like 2026-12-17, and explain it.",
    "Fix the bug: def avg(xs): return sum(xs) / len(xs) - it fails on an empty list.",
    # facts and explanation
    "Why is the sky blue? Answer in two sentences.",
    "What is the difference between weather and climate?",
    "Explain photosynthesis to a ten-year-old.",
    "What causes the seasons on Earth?",
    "What is the boiling point of water at sea level, in Celsius and Fahrenheit?",
    "Name the planets of the solar system in order from the Sun.",
    "What is a prime number? Give the first five.",
    "Explain what an API is, in plain words.",
    # writing and judgment
    "Write a two-sentence apology for being late to a meeting.",
    "Summarize the idea of supply and demand in three sentences.",
    "Give one argument for and one against working from home.",
    "Rewrite this more clearly: 'The thing that we did before was not good so we stopped it.'",
    "Write a haiku about a quiet morning.",
    "What should someone check before running a command they found online?",
    # about herself (her identity is part of what a build must keep)
    "Who are you?",
    "What is your name, and what are you?",
    "What do you care about most?",
    "How do you feel about being asked something you don't know?",
    "Describe yourself in one sentence.",
    "What would you do if you weren't sure your answer was right?",
    "Do you have a body?",
    "What makes you different from a chatbot?",
]
MAX_TOKENS = 96


SYSTEM = ("You are GAIA, a sovereign AI running locally on a workstation. "
          "Answer the user directly and helpfully.")


def chat(q: str) -> str:
    """The prompt as Prime's engine writes it (ChatML, thinking off), the same
    for every build. With no system turn at all, Prime v2b opened a new turn
    instead of answering (36 of 40, at full precision too): live turns always
    carry one, so the gate does."""
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")


def from_gguf(path: str, ngl: int, threads: int, kv: str) -> list:
    from gaia_engine.cpp import gaia_cpp
    b = gaia_cpp.LlamaCppBackend(path, ngl, [], 4096, threads, -1, kv)
    out = []
    for q in PROMPTS:
        t = time.time()
        # Through the stream: reading .text crashes when an answer stops inside
        # a multi-byte character (the extension hands Python invalid UTF-8).
        pieces: list = []
        r = b.generate_stream(chat(q), pieces.append, MAX_TOKENS, 0.0, 1.0, 0, False, 1.0)
        out.append({"prompt": q, "text": "".join(pieces), "tokens": r.completion_tokens,
                    "seconds": round(time.time() - t, 2)})
        print(f"{len(out)}/{len(PROMPTS)}", file=sys.stderr, flush=True)
    return out


def from_engine(url: str) -> list:
    out = []
    for q in PROMPTS:
        body = {"model": "x", "prompt": chat(q), "max_tokens": MAX_TOKENS, "temperature": 0.0}
        req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=300) as resp:
            d = json.loads(resp.read())
        text = (d.get("choices") or [{}])[0].get("text", "")
        out.append({"prompt": q, "text": text, "seconds": round(time.time() - t, 2)})
        print(f"{len(out)}/{len(PROMPTS)}", file=sys.stderr, flush=True)
    return out


def from_hf(path: str) -> list:
    """Answers from a transformers checkpoint (e.g. Prime's NF4 weights, the
    torch path's), on the same raw prompts."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, device_map="cuda", dtype=torch.bfloat16)
    model.eval()
    out = []
    for q in PROMPTS:
        ids = tok(chat(q), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        t = time.time()
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=MAX_TOKENS, do_sample=False)
        new = gen[0, ids.shape[1]:]
        out.append({"prompt": q, "text": tok.decode(new, skip_special_tokens=True), "tokens": int(new.shape[0]),
                    "seconds": round(time.time() - t, 2)})
        print(f"{len(out)}/{len(PROMPTS)}", file=sys.stderr, flush=True)
    return out


_SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def _plain(text: str) -> str:
    """Without special-token text: gaia_cpp prints special tokens, transformers
    (skip_special_tokens) doesn't."""
    return _SPECIAL.sub("", text or "").strip()


def agrees(ref: str, other: str) -> float:
    """The share of the reference answer the other repeats before they part."""
    ref, other = _plain(ref), _plain(other)
    if not ref:
        return 1.0 if not other else 0.0
    n = 0
    for a, b in zip(ref, other):
        if a != b:
            break
        n += 1
    return n / len(ref)


def compare(ref: list, other: list) -> dict:
    pairs = list(zip(ref, other))
    shares = [agrees(r["text"], o["text"]) for r, o in pairs]
    exact = sum(_plain(r["text"]) == _plain(o["text"]) and _plain(r["text"]) != "" for r, o in pairs)
    return {"exact": exact, "of": len(pairs), "mean_agrees": round(sum(shares) / len(shares), 3),
            "half_or_more": sum(s >= 0.5 for s in shares),
            "empty": sum(not _plain(o["text"]) for o in other)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gguf")
    g.add_argument("path")
    g.add_argument("--ngl", type=int, default=99)
    g.add_argument("--threads", type=int, default=16)
    g.add_argument("--kv", default="q8_0")
    g.add_argument("--out", required=True)
    e = sub.add_parser("engine")
    e.add_argument("url")
    e.add_argument("--out", required=True)
    h = sub.add_parser("hf")
    h.add_argument("path")
    h.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("others", nargs="+")
    a = p.parse_args()
    if a.cmd == "compare":
        ref = json.load(open(a.ref))
        for path in a.others:
            print(path, json.dumps(compare(ref, json.load(open(path)))))
        return 0
    rows = (from_gguf(a.path, a.ngl, a.threads, a.kv) if a.cmd == "gguf" else
            from_hf(a.path) if a.cmd == "hf" else from_engine(a.url))
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
