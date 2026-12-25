"""z4k8: with no network and no cached encoding, importing the tokenizer
broke the prompt builder's import and stopped CodeMind's whole test run."""
import builtins
import importlib


def test_offline_counts_are_estimates_and_import_is_fine(monkeypatch):
    real = builtins.__import__

    def no_tiktoken(name, *a, **k):
        if name == "tiktoken":
            raise ImportError("offline")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_tiktoken)
    from gaia_common.utils import tokenizer
    tok = importlib.reload(tokenizer)
    assert tok.count_tokens("the quick brown fox jumps") >= 5
    assert tok.count_tokens("") == 0 and tok.count_tokens(None) == 0
    monkeypatch.setattr(builtins, "__import__", real)
    importlib.reload(tokenizer)


def test_import_doesnt_fetch_anything(monkeypatch):
    import pytest
    tiktoken = pytest.importorskip("tiktoken")
    calls = []
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: calls.append(name))
    from gaia_common.utils import tokenizer
    importlib.reload(tokenizer)
    assert calls == []
    importlib.reload(tokenizer)
