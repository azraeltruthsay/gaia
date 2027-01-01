"""Core's own thoughts on the teacher's prompts, for the mixed thinking set (w6in).

The same real prompts gen_thinking_teacher.py builds (turns.json, then
user_inputs.json), asked of the live Core engine as deliberation asks it:
native thinking, so the engine opens her thought channel (8yyn). Records use
the teacher's shape with source "self"; train_core_thinking.py keeps only a
closed thought with a plain answer after it, so what she wrote inside an
unclosed channel (her short-turn habit) never becomes a target. Nothing here
is written by anyone but her: code only chooses which of her turns are kept.

Usage (in gaia-core, gear 1, Core on the GPU):
  python gen_thinking_self.py [--samples 1] [limit]
"""
import argparse
import json
import sys
import time
import urllib.request

sys.path.insert(0, "/gaia/GAIA_Project/scripts")
import gen_thinking_teacher as teacher  # noqa: E402

ENDPOINT = "http://localhost:8092/v1/chat/completions"
OUT = "/shared/tmp_h1ok/self_core12b.jsonl"


def ask(msgs, max_tokens=1100):
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.55, "top_p": 0.9,
            "chat_template_kwargs": {"enable_thinking": True, "native_thinking": True}}
    req = urllib.request.Request(ENDPOINT, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def one(turn):
    text = turn["user"] if isinstance(turn, dict) else turn
    try:
        intent, msgs = teacher.build("core", turn)
        t = time.time()
        d = ask(msgs)
        m = d["choices"][0]["message"]
        thought, answer = (m.get("reasoning_content") or "").strip(), (m.get("content") or "").strip()
        return {"user": text, "intent": intent, "messages": msgs, "thought": thought or None,
                "answer": answer, "closed": bool(thought and answer),
                "n": (d.get("usage") or {}).get("completion_tokens"), "s": round(time.time() - t, 1),
                "source": "self"}
    except Exception as e:
        return {"user": text, "error": str(e), "source": "self"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1, help="tries per prompt")
    ap.add_argument("limit", nargs="?", type=int)
    args = ap.parse_args()
    turns = json.load(open("/shared/tmp_h1ok/turns.json"))
    have = {t["user"].strip().lower() for t in turns}
    inputs = turns + [t for t in json.load(open("/shared/tmp_h1ok/user_inputs.json"))
                      if t.strip().lower() not in have]
    inputs = inputs[:args.limit or len(inputs)]
    done = closed = 0
    t0 = time.time()
    with open(OUT, "w") as f:
        for turn in inputs:
            for _ in range(args.samples):
                rec = one(turn)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done += 1
                closed += bool(rec.get("closed"))
            if done % 25 == 0:
                print(f"{done} closed={closed} {time.time() - t0:.0f}s", flush=True)
    print(f"{done} closed={closed} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
