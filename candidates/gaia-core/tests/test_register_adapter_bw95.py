"""bw95: the persona adapter is registered at the GAIA engine's /adapter/load,
not vLLM's /v1/load_lora_adapter (which the engine 404s)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import requests

from gaia_core.models._model_pool_impl import ModelPool


def _pool(kind):
    prime = SimpleNamespace(endpoint="http://prime:7777", _loaded_adapters_remote=set(),
                            _detect_engine_kind=lambda: kind)
    return SimpleNamespace(models={"prime": prime}), prime


def _resp(code, body):
    r = MagicMock(status_code=code, content=b"x", text=str(body))
    r.json.return_value = body
    return r


def test_the_gaia_engine_gets_its_own_route(monkeypatch):
    post = MagicMock(return_value=_resp(200, {"ok": True}))
    monkeypatch.setattr(requests, "post", post)
    pool, prime = _pool("gaia")
    assert ModelPool.register_adapter_with_prime(pool, "persona_x", "/models/a/persona_x")
    url, kw = post.call_args[0][0], post.call_args[1]
    assert url == "http://prime:7777/adapter/load"
    assert kw["json"] == {"name": "persona_x", "path": "/models/a/persona_x"}
    assert "persona_x" in prime._loaded_adapters_remote


def test_an_engine_refusal_is_a_failure(monkeypatch):
    monkeypatch.setattr(requests, "post", MagicMock(return_value=_resp(200, {"ok": False, "error": "no"})))
    pool, prime = _pool("gaia")
    assert not ModelPool.register_adapter_with_prime(pool, "persona_x", "/p")
    assert not prime._loaded_adapters_remote


def test_real_vllm_keeps_its_route(monkeypatch):
    post = MagicMock(return_value=_resp(200, {}))
    monkeypatch.setattr(requests, "post", post)
    pool, _ = _pool("vllm")
    assert ModelPool.register_adapter_with_prime(pool, "persona_x", "/p")
    assert post.call_args[0][0] == "http://prime:7777/v1/load_lora_adapter"
