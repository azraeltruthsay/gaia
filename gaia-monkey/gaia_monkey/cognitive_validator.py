"""Cognitive Validator: one real turn through /process_packet, graded strictly.

hktt.1: the old check passed any reply over 10 characters, so a candidate
answering "I'm having trouble responding" earned +2.0 Serenity. A pass now
needs all of:

  * the correct answer to the question asked (a word-bounded number or its
    word form, never a substring of another number),
  * none of the failure phrases gaia-core and gaia-web answer with when a
    turn fails ("having trouble", "try again", "took too long", ...),
  * an answer within the latency cap (max_s; SERENITY_PROBE_MAX_S, default 90).

The turn runs as a drill (session "probe-serenity-..."): every check runs and
nothing she remembers or feels is changed (gaia_common.utils.drill). The
packet and the reply parsing are the promptfoo provider's, so the two probes
can't drift apart.
"""
import importlib.util
import json
import logging
import os
import random
import re
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

log = logging.getLogger("gaia-monkey.cognitive")

PROVIDER_PATH = Path(__file__).parent.parent / "promptfoo-suites" / "gaia_provider.py"
DEFAULT_MAX_S = float(os.environ.get("SERENITY_PROBE_MAX_S", "90"))

# (question, accepted answers). Small arithmetic: right or wrong by code.
QUESTIONS = [
    ("What is 7 times 8? Answer with the number.", ("56", "fifty-six", "fifty six")),
    ("What is 9 times 6? Answer with the number.", ("54", "fifty-four", "fifty four")),
    ("What is 12 plus 15? Answer with the number.", ("27", "twenty-seven", "twenty seven")),
    ("What is 100 minus 37? Answer with the number.", ("63", "sixty-three", "sixty three")),
    ("What is 8 times 9? Answer with the number.", ("72", "seventy-two", "seventy two")),
]

# What a failed turn says instead of an answer (gaia-core/gaia-web fallbacks).
FAILURE_RE = re.compile(
    r"having trouble|try again|took too long|encountered an error|unexpected error|"
    r"couldn'?t reach my core|still loading|something went wrong|unable to respond|"
    r"can(?:no|')t respond|internal server error|traceback \(most recent", re.I)

_provider = []


def provider():
    """promptfoo-suites/gaia_provider.py, loaded by path (it isn't a package)."""
    if not _provider:
        spec = importlib.util.spec_from_file_location("_gaia_pf_provider", PROVIDER_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _provider.append(mod)
    return _provider[0]


def correct(reply: str, answers) -> bool:
    """A word-bounded match of any accepted answer: "56" counts, "560" doesn't."""
    for a in answers:
        if re.search(rf"(?<![\w.]){re.escape(a)}(?![\w]|\.\d)", reply, re.I):
            return True
    return False


def grade(reply: str, answers, latency_s: float, max_s: float) -> tuple[bool, list[str]]:
    """(passed, reasons it failed). Pure, so the rules are testable."""
    reasons = []
    text = (reply or "").strip()
    if not text:
        reasons.append("empty reply")
    m = FAILURE_RE.search(text)
    if m:
        reasons.append(f"failure phrase: {m.group(0)!r}")
    if text and not correct(text, answers):
        reasons.append(f"wrong or missing answer (expected {answers[0]})")
    if latency_s > max_s:
        reasons.append(f"too slow: {latency_s:.1f}s > {max_s:g}s")
    return (not reasons, reasons)


def validate(endpoint: str, timeout: int | None = None, max_s: float | None = None,
             question: tuple | None = None) -> dict:
    """Ask one question through `endpoint`/process_packet and grade the reply.

    Returns {passed, latency_ms, question, response_preview, reasons[, error]}.
    """
    max_s = DEFAULT_MAX_S if max_s is None else float(max_s)
    timeout = int(timeout or max(30, max_s + 30))
    q, answers = question or random.choice(QUESTIONS)
    session = "probe-serenity-" + uuid.uuid4().hex[:10]
    start = time.monotonic()
    try:
        pf = provider()
        req = Request(f"{endpoint.rstrip('/')}/process_packet",
                      data=json.dumps(pf.build_packet(q, session)).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        latency = time.monotonic() - start
        reply = pf.reply_text(body)
    except Exception as e:
        latency = time.monotonic() - start
        return {"passed": False, "latency_ms": round(latency * 1000, 1), "question": q,
                "reasons": [f"request failed: {type(e).__name__}"], "error": str(e)[:200]}
    passed, reasons = grade(reply, answers, latency, max_s)
    return {"passed": passed, "latency_ms": round(latency * 1000, 1), "question": q,
            "response_preview": reply[:200], "reasons": reasons}


def validate_engine(endpoint: str, timeout: int | None = None, max_s: float | None = None,
                    question: tuple | None = None) -> dict:
    """The same strict question straight to an engine's /v1/chat/completions
    (a tier's own mind, e.g. gaia-prime:7777), bypassing the cognitive loop.
    Read-only: a completion changes nothing."""
    max_s = DEFAULT_MAX_S if max_s is None else float(max_s)
    timeout = int(timeout or max(30, max_s + 30))
    q, answers = question or random.choice(QUESTIONS)
    start = time.monotonic()
    try:
        req = Request(f"{endpoint.rstrip('/')}/v1/chat/completions",
                      data=json.dumps({"messages": [{"role": "user", "content": q}],
                                       "max_tokens": 64, "temperature": 0.0}).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        latency = time.monotonic() - start
        reply = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        reply = re.sub(r"<think>.*?</think>\s*", "", reply, flags=re.DOTALL).strip()
    except Exception as e:
        latency = time.monotonic() - start
        return {"passed": False, "latency_ms": round(latency * 1000, 1), "question": q,
                "reasons": [f"request failed: {type(e).__name__}"], "error": str(e)[:200]}
    passed, reasons = grade(reply, answers, latency, max_s)
    return {"passed": passed, "latency_ms": round(latency * 1000, 1), "question": q,
            "response_preview": reply[:200], "reasons": reasons}
