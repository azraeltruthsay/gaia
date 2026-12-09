"""2fmh: items on a project's record related to what was just said."""
from gaia_core.cognition.project_lookup import related

VEC = {"tier 7 humans?": [1, 0, 0], "Tiers by supply chain": [0.3, 0.95, 0], "Spirits rule": [0, 0, 1],
       "Humans settle late": [0.6, 0.8, 0], "lol nice": [-1, 0, 0]}


def encode(texts):
    return [VEC[t] for t in texts]


REST = [{"text": t} for t in ("Tiers by supply chain", "Spirits rule", "Humans settle late")]


def test_meaning_and_shared_words():
    # 0.6 + "human"; 0.3 + "tier" (plural folded); "Spirits rule" 0.0
    assert [i["text"] for i in related("tier 7 humans?", REST, encode)] == [
        "Humans settle late", "Tiers by supply chain"]
    assert [i["text"] for i in related("tier 7 humans?", REST, encode, k=1)] == ["Humans settle late"]


def test_small_talk_brings_nothing():
    assert related("lol nice", REST, encode) == []


def test_words_alone_without_an_embedder(monkeypatch):
    import gaia_core.cognition.project_lookup as L
    monkeypatch.setattr(L, "_encoder", lambda: None)
    assert [i["text"] for i in related("Are the humans settled?", REST, floor=0.1)] == ["Humans settle late"]
