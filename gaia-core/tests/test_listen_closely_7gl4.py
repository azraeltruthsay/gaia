"""7gl4: listening closely, her hearing used on purpose."""
import types

import pytest

from gaia_core.cognition import listen_closely as lc


@pytest.fixture(autouse=True)
def _monologue_log(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("LISTEN_CLOSELY", raising=False)


@pytest.mark.parametrize("text,words", [
    ("Is that a dog?", ["dog"]),
    ("is that a dog or a wolf?", ["dog", "wolf"]),
    ("Do you hear rain in this?", ["rain"]),
    ("Listen closely for a door closing", ["door closing"]),
    ("does this sound like a church bell to you", ["church bell"]),
    ("Is that a dog, or am I imagining it?", ["dog"]),
    ("Can you hear the train, the horn and the brakes?", ["train", "horn", "brakes"]),
    ("What do you hear?", []),
    ("Is that it?", []),
    ("What's this noise?", []),
])
def test_words_the_message_names(text, words):
    assert lc.words_named(text) == words


def test_asks_about_sound():
    assert lc.asks_about_sound("What's this noise?") and lc.asks_about_sound("listen closely")
    assert not lc.asks_about_sound("Tell me a joke")


class _P:
    def __init__(self, audio=True, huds=None):
        self.content = types.SimpleNamespace(
            audio_payloads=[{"data_base64": "QUJD", "sample_rate": None}] if audio else [],
            data_fields=([types.SimpleNamespace(key="audio_hud", value=huds)] if huds else []))


def _fake_hear(calls):
    def hear(b64, sr=None, labels=True, ask=None):
        calls.append(ask)
        return {"asked": [{"words": w, "score": 0.6 if "dog" in w else 0.0, "rank": 1 if "dog" in w else 391,
                           "of": 527 + len(ask)} for w in ask]}
    return hear


def test_named_words_are_listened_for_without_asking_her(monkeypatch):
    calls = []
    monkeypatch.setattr("gaia_core.utils.hearing_hud.hear", _fake_hear(calls))
    p = _P()
    out = lc.run(p, "Is that a dog or a door?", "s",
                 generate=lambda m: (_ for _ in ()).throw(AssertionError("asked her")))
    assert calls == [["dog", "door"]]
    assert out == ("Your hearing listened closely for: dog (0.60, the best fit of all 529 sounds); "
                   "door (0.00, 391st best fit of 529 sounds).")
    assert p.content.data_fields[-1].key == "audio_hud" and p.content.data_fields[-1].value == [out]


def test_she_chooses_what_to_listen_for(monkeypatch):
    calls, seen = [], []
    monkeypatch.setattr("gaia_core.utils.hearing_hud.hear", _fake_hear(calls))
    p = _P(huds=["Your hearing named this clip: Bark (0.67)."])
    gen = lambda m: seen.append(m) or "THOUGHT: could be a dog\nLISTEN FOR: a dog barking, a wolf"
    assert lc.run(p, "What's that noise?", "s", generate=gen)
    assert calls == [["dog barking", "wolf"]]
    assert p.content.data_fields[0].value[0] == "Your hearing named this clip: Bark (0.67)."
    assert p.content.data_fields[0].value[1].startswith("Your hearing listened closely for: dog barking")
    assert "Bark (0.67)" in seen[0][1]["content"] and "What's that noise?" in seen[0][1]["content"]


def test_she_can_choose_nothing(monkeypatch):
    monkeypatch.setattr("gaia_core.utils.hearing_hud.hear", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    p = _P(huds=["Your hearing named this clip: Bark (0.67)."])
    assert lc.run(p, "What's that noise?", "s", generate=lambda m: "THOUGHT: it's clear\nLISTEN FOR: NOTHING") is None
    assert p.content.data_fields[-1].key == "audio_hud"


@pytest.mark.parametrize("audio,text,gen", [
    (False, "Is that a dog?", None),                # no clip
    (True, "Tell me a joke", lambda m: "LISTEN FOR: a dog"),   # not about the sound
    (True, "What do you hear?", None),              # no mind on the GPU to ask
])
def test_nothing_happens_without_a_reason(monkeypatch, audio, text, gen):
    monkeypatch.setattr("gaia_core.utils.hearing_hud.hear", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert lc.run(_P(audio=audio), text, "s", generate=gen) is None


def test_switch_off(monkeypatch):
    monkeypatch.setenv("LISTEN_CLOSELY", "0")
    monkeypatch.setattr("gaia_core.utils.hearing_hud.hear", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert lc.run(_P(), "Is that a dog?", "s") is None


def test_hearing_unreachable_adds_nothing(monkeypatch):
    monkeypatch.setattr("gaia_core.utils.hearing_hud.hear", lambda *a, **k: None)
    p = _P()
    assert lc.run(p, "Is that a dog?", "s") is None and p.content.data_fields == []
