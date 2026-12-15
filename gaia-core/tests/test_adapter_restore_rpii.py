"""rpii: the gaia engine's adapter is one setting shared by every client. A
one-shot call with an adapter put back gaia-core's own idea of it (usually
None), so a CodeMind sleep task took another client's adapter away mid-run.
What the engine had is what gets put back."""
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
    monkeypatch.setattr(m, "_resolve_adapter_path", lambda name: f"/models/{name}")
    monkeypatch.setattr(m, "create_chat_completion", lambda **kw: {"ok": engine.active})
    return m


def test_another_clients_adapter_is_put_back(monkeypatch):
    engine = Engine(active="prime_thinking_v3")
    m = _model(engine, monkeypatch, own=None)
    out = m.create_chat_completion_with_adapter("code-architect", [{"role": "user", "content": "x"}])
    assert out == {"ok": "code-architect"}
    assert engine.active == "prime_thinking_v3"
    assert engine.sets == ["code-architect", "prime_thinking_v3"]


def test_base_model_stays_base(monkeypatch):
    engine = Engine(active=None)
    m = _model(engine, monkeypatch, own="stale")
    m.create_chat_completion_with_adapter("code-architect", [])
    assert engine.active is None


def test_unreadable_engine_falls_back_to_own_view(monkeypatch):
    engine = Engine(active="prime_thinking_v3", status_ok=False)
    m = _model(engine, monkeypatch, own=None)
    m.create_chat_completion_with_adapter("code-architect", [])
    assert engine.active is None  # the old behaviour, only when the engine can't say


def test_a_streamed_answer_keeps_the_adapter_to_its_end(monkeypatch):
    """a0aw.14: it used to be put back before the first token."""
    engine = Engine(active=None)
    m = _model(engine, monkeypatch)

    def stream(**kw):
        for _ in range(3):
            yield engine.active
    monkeypatch.setattr(m, "create_chat_completion", stream)
    chunks = m.create_chat_completion_with_adapter("prime_thinking_v3", [], stream=True)
    assert engine.active is None            # nothing is switched until it is read
    assert next(chunks) == "prime_thinking_v3" and m.adapter_held("prime_thinking_v3")
    chunks.close()                          # stopped early: put back
    assert engine.active is None
    assert list(m.create_chat_completion_with_adapter("prime_thinking_v3", [], stream=True)) == ["prime_thinking_v3"] * 3
    assert engine.active is None
