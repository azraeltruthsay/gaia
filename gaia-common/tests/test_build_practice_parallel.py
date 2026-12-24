"""Practice tasks side by side (995m.5): each thread keeps its own last call
and its own close line, and a parallel run scores every task once."""
import importlib
import importlib.util
import io
import json
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

TASK = """=== title
Add three.
=== file
add.py
=== spec
add() takes an optional third number.
=== start
def add(a, b):
    return a + b
=== keep
from add import add
def test_two():
    assert add(1, 2) == 3
=== visible
from add import add
def test_three():
    assert add(1, 2, 3) == 6
=== hidden
from add import add
def test_zero():
    assert add(0, 0, 0) == 0
=== solution
def add(a, b, c=0):
    return a + b + c
"""
FULL = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b, c=0):\n    return a + b + c\n```"


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_TOOLS", "1")
    monkeypatch.delenv("PRACTICE_SELF_TESTS", raising=False)
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def _in_threads(fn, n=2):
    out, threads = {}, []
    for i in range(n):
        threads.append(threading.Thread(target=lambda i=i: out.__setitem__(i, fn(i))))
        threads[-1].start()
    for t in threads:
        t.join()
    return out


def test_each_thread_reads_back_its_own_last_call(bp):
    practice = importlib.import_module("self_repair_practice")
    gate = threading.Barrier(2)

    def call(i):
        practice.LAST_CALL.clear()
        practice.LAST_CALL["thought"] = f"thought {i}"
        gate.wait()            # both have written before either reads
        return practice.LAST_CALL["thought"], dict(bp.last_call("x_"))
    out = _in_threads(call)
    assert out[0][0] == "thought 0" and out[1][0] == "thought 1"
    assert out[1][1] == {"x_thought": "thought 1"}


def test_each_thread_closes_its_thought_with_its_own_line(bp, monkeypatch):
    practice = importlib.import_module("self_repair_practice")
    sent = {}
    raw = b'data: {"choices": [{"delta": {"content": "ok"}}]}\ndata: [DONE]\n'

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, **k):
        body = json.loads(req.data)
        sent[threading.current_thread().name] = body["chat_template_kwargs"]["thinking_close_text"]
        return Resp(raw)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setenv("PRACTICE_THOUGHT_BUDGET", "64")
    gate = threading.Barrier(2)

    def call(i):
        practice.set_close_line(f"close {i}")
        gate.wait()
        practice._ask_once("prime", "write x", 0.2, think=True)
        return threading.current_thread().name
    names = _in_threads(call)
    assert sent[names[0]] == "close 0" and sent[names[1]] == "close 1"
    practice.set_close_line(None)
    assert practice.close_line() == practice.CLOSE_LINE


def test_a_parallel_run_scores_every_task_once_two_at_a_time(bp, monkeypatch, tmp_path):
    practice = importlib.import_module("self_repair_practice")
    (tmp_path / "tasks" / "level3").mkdir(parents=True)
    for name in ("a", "b", "c"):
        (tmp_path / "tasks" / "level3" / f"{name}.task").write_text(TASK)
    lock, now, most = threading.Lock(), [0], [0]

    def ask(mind, prompt, temperature, think):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.3)
        with lock:
            now[0] -= 1
        return FULL
    monkeypatch.setattr(practice, "_ask", ask)
    bp.run(tmp_path, "prime", [3], [], 3, [0.3], True, parallel=2)
    rows = [json.loads(line) for f in tmp_path.glob("results-*.jsonl") for line in f.read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == ["a", "b", "c"]
    assert most[0] == 2


def test_a_run_reports_how_close_she_came_on_her_first_and_last_try(bp, tmp_path, capsys):
    """Built or not hides progress: a run also prints the share of the tests
    her first and her last try passed (2026-12-18)."""
    (tmp_path / "tasks" / "level1").mkdir(parents=True)
    (tmp_path / "tasks" / "level1" / "add.task").write_text(TASK, encoding="utf-8")
    unchanged = "SCOPE: change add\nTOOL: functions\n```python\ndef add(a, b):\n    return a + b\n```"
    row = {"id": "add", "level": 1, "outcome": "built", "rounds": ["visible tests fail", "built"],
           "tries": [{"answer": unchanged}, {"answer": FULL}]}
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps(row) + "\n", encoding="utf-8")
    shares = bp.near(tmp_path, [results], quiet=True)
    out = capsys.readouterr().out
    assert shares == {1: [1.0]}
    assert "level 1: 100% of the tests passed on average, 1 tasks (first try 0%)" in out
    assert "L1 add" not in out          # quiet: the level line only


def test_a_practice_request_names_its_adapter(bp, monkeypatch):
    """995m.3: the adapter goes with each request; the shared one isn't touched."""
    practice = importlib.import_module("self_repair_practice")
    sent = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        sent.append((req.full_url, json.loads(req.data) if req.data else None))
        chunk = json.dumps({"choices": [{"delta": {"content": "ok"}}]})
        return Resp(f"data: {chunk}\n\ndata: [DONE]\n\n".encode())
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setenv("PRACTICE_ADAPTER", "prime_thinking_v3")
    assert practice._ask("prime", "hi", 0.0) == "ok"
    assert [u.endswith("/v1/chat/completions") for u, _ in sent] == [True]   # no /adapter/set
    assert sent[0][1]["adapter"] == "prime_thinking_v3"


def test_a_busy_engine_is_waited_for_not_scored(bp, monkeypatch):
    """2026-12-19: a 503 with retry_after_ms failed a whole run at once."""
    from urllib.error import HTTPError
    practice = importlib.import_module("self_repair_practice")
    calls, slept = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(1)
        if len(calls) < 3:
            raise HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b'{"retry_after_ms": 2000}'))
        chunk = json.dumps({"choices": [{"delta": {"content": "ok"}}]})
        return Resp(f"data: {chunk}\n\ndata: [DONE]\n\n".encode())
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", slept.append)
    assert practice._ask_once("prime", "hi") == "ok"
    assert len(calls) == 3 and slept == [2.0, 2.0]
