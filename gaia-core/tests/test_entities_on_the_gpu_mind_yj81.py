"""yj81.1: entity extraction goes to the mind holding the GPU. In gear 2
Core's engine is its CPU copy (1.8 s on a turn's path); Prime holds the GPU."""
import json

from gaia_core.cognition.nlu import intent_detection as idn


class _Resp:
    def __init__(self, text):
        self._b = json.dumps({"choices": [{"message": {"content": text}}]}).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _run(monkeypatch, role):
    import gaia_core.cognition.agent_core as ac
    monkeypatch.setattr(ac, "_gpu_role", lambda: role)
    monkeypatch.setenv("PRIME_ENDPOINT", "http://prime.test:7777")
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"], seen["body"], seen["headers"] = req.full_url, json.loads(req.data), dict(req.headers)
        return _Resp('["rowing boat"]')
    monkeypatch.setattr(idn, "urlopen", fake_urlopen)
    got = idn.extract_entities_neural("What colour would you paint a little rowing boat?")
    return got, seen


def test_prime_on_the_gpu_gets_it_without_thinking(monkeypatch):
    got, seen = _run(monkeypatch, "prime")
    assert got == ["rowing boat"]
    assert seen["url"] == "http://prime.test:7777/v1/chat/completions"
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_core_on_the_gpu_keeps_it(monkeypatch):
    got, seen = _run(monkeypatch, "lite")
    assert got == ["rowing boat"]
    assert seen["url"] == idn._NANO_ENDPOINT + "/v1/chat/completions"
    assert "chat_template_kwargs" not in seen["body"]


def test_both_on_the_cpu_stays_with_core(monkeypatch):
    _, seen = _run(monkeypatch, None)
    assert seen["url"].startswith(idn._NANO_ENDPOINT)
