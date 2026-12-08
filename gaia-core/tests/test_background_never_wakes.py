"""Background work never wakes her (gi-2d8e35): the missed-message sweep asked
Prime every 30 min through the night; the 503 self-healing posted /gpu/wake
and at 22:04 PST on 2026-12-07 moved her parked -> awake."""
from types import SimpleNamespace

import pytest

from gaia_core.models import vllm_remote_model as vr


class Resp:
    def __init__(self, code, body=None):
        self.status_code, self._body, self.text = code, body or {}, ""

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise vr.requests.exceptions.HTTPError(str(self.status_code))


def _client(monkeypatch, code=503):
    m = vr.VLLMRemoteModel.__new__(vr.VLLMRemoteModel)
    m.endpoint, m.timeout, m._active_adapter, m.model_name = "http://gaia-prime:7777", 5, None, "/models/prime"
    calls = []

    def post(url, json=None, timeout=None):
        calls.append(url)
        if code == "down":
            raise vr.requests.exceptions.ConnectionError("down")
        return Resp(code)
    m._session = SimpleNamespace(post=post)
    monkeypatch.setattr(vr.VLLMRemoteModel, "_training_cache", (0.0, False))
    monkeypatch.setattr(vr.requests, "get", lambda *a, **k: Resp(200, {"state": "parked"}))
    woke = []
    monkeypatch.setattr(vr.requests, "post", lambda url, **k: woke.append(url) or Resp(200))
    monkeypatch.setattr(vr.time, "sleep", lambda s: None)
    return m, calls, woke


def test_background_503_fails_fast_and_wakes_nothing(monkeypatch):
    m, calls, woke = _client(monkeypatch)
    with vr.no_wake(), pytest.raises(RuntimeError, match="doesn't wake her"):
        m._post("/v1/chat/completions", {"messages": []})
    assert woke == [] and len(calls) == 1


def test_background_unreachable_wakes_nothing(monkeypatch):
    m, calls, woke = _client(monkeypatch, code="down")
    with vr.no_wake(), pytest.raises(RuntimeError):
        m._post("/v1/chat/completions", {"messages": []})
    assert woke == []


def test_scope_ends_and_nests():
    assert vr.waking_allowed()
    with vr.no_wake():
        with vr.no_wake():
            assert not vr.waking_allowed()
        assert not vr.waking_allowed()
    assert vr.waking_allowed()


def test_chat_generator_falls_through_to_the_loaded_mind():
    from gaia_core.cognition.self_review import chat_generator
    seen = []

    class Mind:
        def __init__(self, name, ok):
            self.name, self.ok = name, ok

        def create_chat_completion(self, **kw):
            seen.append((self.name, vr.waking_allowed()))
            if not self.ok:
                raise RuntimeError("model not loaded (503); background work doesn't wake her")
            return {"choices": [{"message": {"content": "from core"}}]}
    pool = SimpleNamespace(get_model_for_role=lambda r: Mind(r, r == "core"))
    assert chat_generator(pool)([{"role": "user", "content": "x"}]) == "from core"
    assert seen == [("prime", False), ("core", False)]
    assert vr.waking_allowed()


def test_sleep_tasks_run_in_no_wake():
    from gaia_core.cognition import sleep_task_scheduler as sts
    seen = []
    sched = sts.SleepTaskScheduler.__new__(sts.SleepTaskScheduler)
    import threading
    sched._wake_event = threading.Event()
    sched._emit_task_exec = lambda *a, **k: None
    task = SimpleNamespace(task_id="t", task_type="x", handler=lambda: seen.append(vr.waking_allowed()),
                           last_run=None, run_count=0, last_error=None)
    assert sched.execute_task(task) is True
    assert seen == [False] and vr.waking_allowed()
