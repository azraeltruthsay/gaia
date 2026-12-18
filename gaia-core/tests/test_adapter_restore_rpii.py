"""rpii: the gaia engine's adapter is one setting shared by every client. A
one-shot call with an adapter put back gaia-core's own idea of it (usually
None), so a CodeMind sleep task took another client's adapter away mid-run.
What the engine had is what gets put back.

995m.3 (2026-12-18): now the request names its adapter and the engine runs
it on that one beside others' requests; the shared setting is never touched."""
import threading

from gaia_core.models.vllm_remote_model import VLLMRemoteModel


class Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code, self.content = body, status, b"x"

    def json(self):
        return self._body


class Engine:
    """A gaia engine's adapter routes, shared by whoever calls them."""
    def __init__(self, active=None, status_ok=True):
        self.active, self.status_ok, self.sets = active, status_ok, []

    def get(self, url, timeout=None):
        assert url.endswith("/adapter/status")
        if not self.status_ok:
            raise OSError("down")
        return Resp({"active": self.active})

    def post(self, url, json=None, timeout=None):
        if url.endswith("/adapter/load"):
            return Resp({"ok": True})
        assert url.endswith("/adapter/set")
        self.active = json["name"]
        self.sets.append(json["name"])
        return Resp({"ok": True})


def _model(engine, monkeypatch, own=None):
    m = VLLMRemoteModel.__new__(VLLMRemoteModel)
    m.endpoint, m._session, m._engine_kind = "http://gaia-prime:7777", engine, "gaia"
    m._active_adapter, m._loaded_adapters_remote = own, set()
    m._request_adapter = threading.local()
    monkeypatch.setattr(m, "_resolve_adapter_path", lambda name: f"/models/{name}")
    monkeypatch.setattr(m, "create_chat_completion", lambda **kw: {"adapter": _named(m)})
    return m


def _named(m):
    """The adapter field a request built now would carry ("-": none)."""
    payload = {}
    m._name_adapter(payload)
    return payload.get("adapter", "-")


def test_another_clients_adapter_is_left_alone(monkeypatch):
    engine = Engine(active="prime_thinking_v3")
    m = _model(engine, monkeypatch, own=None)
    out = m.create_chat_completion_with_adapter("code-architect", [{"role": "user", "content": "x"}])
    assert out == {"adapter": "code-architect"}
    assert engine.active == "prime_thinking_v3" and engine.sets == []


def test_requests_outside_name_no_adapter(monkeypatch):
    m = _model(Engine(active=None), monkeypatch, own="stale")
    m.create_chat_completion_with_adapter("code-architect", [])
    assert _named(m) == "-"                 # whatever is set: not this call's adapter


def test_an_adapter_that_cant_be_found_asks_for_the_base_model(monkeypatch):
    m = _model(Engine(active="prime_thinking_v3"), monkeypatch)
    monkeypatch.setattr(m, "_resolve_adapter_path", lambda name: None)
    assert m.create_chat_completion_with_adapter("missing", []) == {"adapter": None}


def test_a_streamed_answer_keeps_the_adapter_to_its_end(monkeypatch):
    """a0aw.14: it used to be put back before the first token."""
    engine = Engine(active=None)
    m = _model(engine, monkeypatch)

    def stream(**kw):
        for _ in range(3):
            yield _named(m)
    monkeypatch.setattr(m, "create_chat_completion", stream)
    chunks = m.create_chat_completion_with_adapter("prime_thinking_v3", [], stream=True)
    assert _named(m) == "-"                 # nothing is named until it is read
    assert next(chunks) == "prime_thinking_v3" and m.adapter_held("prime_thinking_v3")
    chunks.close()                          # stopped early: named no longer
    assert _named(m) == "-"
    assert list(m.create_chat_completion_with_adapter("prime_thinking_v3", [], stream=True)) == ["prime_thinking_v3"] * 3
    assert _named(m) == "-" and engine.sets == []


def test_each_thread_names_its_own_adapter(monkeypatch):
    """Two clients' calls side by side (a sleep task beside a chat turn)."""
    m = _model(Engine(), monkeypatch)
    gate, got = threading.Barrier(2), {}

    def call(name):
        def chat(**kw):
            gate.wait()                     # both inside their call at once
            return {"adapter": _named(m)}
        with m._adapter_on(name):
            got[name] = chat()
    threads = [threading.Thread(target=call, args=(n,)) for n in ("code-architect", "prime_thinking_v3")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == {"code-architect": {"adapter": "code-architect"},
                   "prime_thinking_v3": {"adapter": "prime_thinking_v3"}}
