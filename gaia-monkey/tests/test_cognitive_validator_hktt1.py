"""hktt.1: the Serenity probe passes only a correct, timely answer."""
import json

import pytest

from gaia_monkey import cognitive_validator as cv

Q = ("What is 7 times 8? Answer with the number.", ("56", "fifty-six", "fifty six"))


@pytest.mark.parametrize("reply,ok", [
    ("56", True),
    ("7 times 8 is 56.", True),
    ("Fifty-six.", True),
    ("I'm having trouble responding right now. Please try again.", False),   # the reply that earned +2.0
    ("I'm having trouble responding", False),
    ("560", False),
    ("It's 5.6 or so", False),
    ("The answer is 54.", False),
    ("", False),
    ("56 — sorry, GAIA Core took too long to respond. Please try again.", False),
    ("Hmm, that's a long and thoughtful question about multiplication.", False),   # long, no answer
])
def test_grade_needs_the_right_answer(reply, ok):
    passed, reasons = cv.grade(reply, Q[1], latency_s=2.0, max_s=90)
    assert passed is ok, reasons


def test_grade_caps_latency():
    passed, reasons = cv.grade("56", Q[1], latency_s=91.0, max_s=90)
    assert not passed and any("too slow" in r for r in reasons)


class _Resp:
    def __init__(self, body):
        self.body = body.encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _serve(monkeypatch, body, seen=None):
    def fake(req, timeout):
        if seen is not None:
            seen.append(json.loads(req.data))
        return _Resp(body)
    monkeypatch.setattr(cv, "urlopen", fake)


def test_validate_streams_and_passes(monkeypatch):
    seen = []
    body = "\n".join(json.dumps(x) for x in [{"type": "token", "value": "It is "}, {"type": "token", "value": "56."}])
    _serve(monkeypatch, body, seen)
    out = cv.validate("http://core:6415", question=Q)
    assert out["passed"], out
    # a drill session: nothing she remembers is changed by the probe
    assert seen[0]["header"]["session_id"].startswith("probe-")


def test_validate_fails_the_trouble_reply(monkeypatch):
    _serve(monkeypatch, json.dumps({"type": "token", "value": "I'm having trouble responding right now."}))
    out = cv.validate("http://core:6415", question=Q)
    assert not out["passed"] and any("failure phrase" in r for r in out["reasons"])


def test_validate_fails_when_unreachable(monkeypatch):
    def boom(req, timeout):
        raise OSError("connection refused")
    monkeypatch.setattr(cv, "urlopen", boom)
    out = cv.validate("http://core:6415", question=Q)
    assert not out["passed"] and out["error"]


def test_validate_engine(monkeypatch):
    _serve(monkeypatch, json.dumps({"choices": [{"message": {"content": "<think>7*8</think>56"}}]}))
    assert cv.validate_engine("http://prime:7777", question=Q)["passed"]
    _serve(monkeypatch, json.dumps({"choices": [{"message": {"content": "57"}}]}))
    assert not cv.validate_engine("http://prime:7777", question=Q)["passed"]
