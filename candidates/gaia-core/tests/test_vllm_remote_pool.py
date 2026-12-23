"""qk47: the Prime client's HTTP pool is sized for concurrent calls, not
requests' default of 10, and only GETs are retried by the adapter."""
from gaia_core.models.vllm_remote_model import VLLMRemoteModel


def _adapter(model):
    return model._session.get_adapter("http://gaia-prime:7777/v1/chat/completions")


def _make(monkeypatch, **config):
    monkeypatch.delenv("VLLM_HTTP_POOL_SIZE", raising=False)
    return VLLMRemoteModel({"endpoint": "http://gaia-prime:7777", "path": "/models/prime", **config})


def test_default_pool_is_larger_than_requests_default(monkeypatch):
    adapter = _adapter(_make(monkeypatch))
    assert adapter._pool_maxsize == 16 and adapter._pool_connections == 16


def test_pool_follows_configured_slots(monkeypatch):
    assert _adapter(_make(monkeypatch, slots=5))._pool_maxsize == 24


def test_explicit_pool_size_wins(monkeypatch):
    assert _adapter(_make(monkeypatch, slots=5, http_pool_size=40))._pool_maxsize == 40
    monkeypatch.setenv("VLLM_HTTP_POOL_SIZE", "33")
    m = VLLMRemoteModel({"endpoint": "http://gaia-prime:7777", "path": "/models/prime"})
    assert _adapter(m)._pool_maxsize == 33


def test_bad_pool_size_falls_back(monkeypatch):
    assert _adapter(_make(monkeypatch, http_pool_size="lots"))._pool_maxsize == 16


def test_adapter_retries_only_gets(monkeypatch):
    retry = _adapter(_make(monkeypatch)).max_retries
    assert retry.connect == 0
    assert retry.is_retry("GET", 502) and not retry.is_retry("POST", 502)
    assert retry._is_method_retryable("GET") and not retry._is_method_retryable("POST")
