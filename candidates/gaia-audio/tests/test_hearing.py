"""2026-11-17: her hearing sense measures what Core's audio tower can't."""
import re

import numpy as np

from gaia_audio import hearing

SR = 16000


def _tone(freqs, secs=2.0, amp=0.3):
    t = np.arange(int(SR * secs)) / SR
    return sum(amp * np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)


def test_silence():
    m = hearing.measure(np.zeros(SR * 2), SR)
    assert m["silent"] and "silence" in hearing.hud_line(m, [])


def test_steady_tone_named():
    m = hearing.measure(_tone([440]), SR)
    assert m["tonal"] and m["notes"] == ["A4"] and abs(m["tones_hz"][0] - 440) < 5


def test_chord_is_three_tones():
    m = hearing.measure(_tone([329.6, 392.0, 493.9]), SR)   # E minor
    assert m["notes"] == ["E4", "G4", "B4"]
    assert "chord" in hearing.hud_line(m, [])


def test_rising_sweep():
    t = np.arange(SR * 2) / SR
    f = 300 * (4 ** (t / 2))                                # 300 -> 1200 Hz
    x = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / SR)
    m = hearing.measure(x, SR)
    assert "rises" in m["movement"] and "tones_hz" not in m


def test_pulses_counted():
    x = np.zeros(SR * 3)
    tone = _tone([660], secs=0.2)
    for start in (0.2, 1.0, 1.8):
        i = int(start * SR)
        x[i:i + len(tone)] = tone
    assert hearing.measure(x, SR)["sounds"] == 3


def test_white_noise():
    rng = np.random.default_rng(0)
    m = hearing.measure(0.1 * rng.standard_normal(SR * 2), SR)
    assert not m["tonal"] and m["noise_colour"].startswith("flat")


def test_labels_in_line():
    line = hearing.hud_line(hearing.measure(_tone([440]), SR), [{"label": "Sine wave", "score": 0.8}])
    assert line.startswith("Your hearing named this clip: Sine wave (0.80).")
    assert re.search(r"Measured: one steady tone at 44[01] Hz \(A4\)\.", line)


# ── 2027-01-01 (idr0.7.3): CLAP names the sound, sound by sound, and her words ──

import os  # noqa: E402

import pytest  # noqa: E402


def test_line_carries_sounds_by_time_and_her_words():
    m = hearing.measure(_tone([440]), SR)
    line = hearing.hud_line(m, [{"label": "Bark", "score": 0.67}],
                            [{"label": "Bark", "start": 0.0, "end": 1.07, "score": 0.68},
                             {"label": "Rain on surface", "start": 2.98, "end": 5.98, "score": 0.45}],
                            [{"words": "a door closing", "score": 0.0, "rank": 391, "of": 529},
                             {"words": "a dog barking", "score": 0.6, "rank": 1, "of": 529}])
    assert "Sound by sound: Bark 0.0-1.1 s, Rain on surface 3.0-6.0 s." in line
    assert "a door closing (0.00, 391st best fit of 529)" in line and "a dog barking (0.60, 1st best fit" in line


def test_ordinals():
    assert [hearing._ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st", "111th"]


def test_no_clap_on_disk_falls_back_to_ast(monkeypatch):
    monkeypatch.setattr(hearing, "_clap_obj", None)
    monkeypatch.setattr(hearing, "_clap_failed", False)
    monkeypatch.setattr(hearing, "SOUND_MODEL_DIR", "/nonexistent/clap")
    monkeypatch.setattr(hearing, "_classifier", lambda: None)
    assert hearing._clap() is None
    assert hearing.classify(_tone([440]), SR) == []
    assert hearing.ask(_tone([440]), SR, ["a bell"]) == []
    assert hearing.label_spans(_tone([440]), SR, [[0, 1], [1.5, 2]]) == []
    r = hearing.hear(_tone([440]), SR, ask_about=["a bell"])
    assert r["labels"] == [] and r["spans"] == [] and r["asked"] == []


def test_speech_clip_gets_no_sound_by_sound(monkeypatch):
    called = []
    monkeypatch.setattr(hearing, "classify", lambda *a, **k: [{"label": "Narration, monologue", "score": 0.48}])
    monkeypatch.setattr(hearing, "label_spans",
                        lambda *a, **k: called.append(1) or [{"label": "x", "start": 0, "end": 1, "score": 1}])
    r = hearing.hear(_tone([200, 300]), SR)
    assert not called and r["spans"] == []


def test_silence_asks_nothing(monkeypatch):
    monkeypatch.setattr(hearing, "ask", lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked")))
    r = hearing.hear(np.zeros(SR), SR, ask_about=["a bell"])
    assert r["asked"] == [] and "silence" in r["hud"]


_CLAP = os.path.isdir(hearing.SOUND_MODEL_DIR)


@pytest.mark.skipif(not _CLAP, reason="CLAP not on disk")
def test_real_clap_names_a_tone_and_scores_words():
    r = hearing.hear(_tone([440], secs=3.0), SR, ask_about=["a pure sine tone", "a dog barking"])
    assert r["labels"] and r["labels"][0]["label"] in ("Sine wave", "Beep, bleep", "Tuning fork", "Hum")
    tone, dog = r["asked"]
    assert tone["rank"] < dog["rank"] and tone["of"] == 527 + 2


def test_names_lead_and_plain_measurements_stay_out():
    noise = np.random.default_rng(0).normal(0, 0.2, SR * 2)
    line = hearing.hud_line(hearing.measure(noise, SR), [{"label": "Rain", "score": 0.5}])
    assert line == "Your hearing named this clip: Rain (0.50)."
    three = np.concatenate([np.concatenate([_tone([660], 0.2), np.zeros(int(SR * 0.3))]) for _ in range(3)])
    line = hearing.hud_line(hearing.measure(three, SR), [{"label": "Beep, bleep", "score": 0.5}])
    assert "Measured: 3 separate sounds" in line


def test_without_names_the_measurements_lead_as_before():
    line = hearing.hud_line(hearing.measure(_tone([440]), SR), [])
    assert line.startswith("Your hearing measured this clip: 2.0 s;")


def test_names_first_is_a_switch(monkeypatch):
    monkeypatch.setattr(hearing, "_NAMES_FIRST", False)
    line = hearing.hud_line(hearing.measure(_tone([440]), SR), [{"label": "Sine wave", "score": 0.8}])
    assert line.startswith("Your hearing measured this clip:") and "Sounds like: Sine wave (0.80)." in line


def test_a_weak_second_name_is_left_out(monkeypatch):
    monkeypatch.setattr(hearing, "classify", lambda *a, **k: [
        {"label": "Female speech, woman speaking", "score": 0.17}, {"label": "Bow-wow", "score": 0.12},
        {"label": "Speech", "score": 0.16}])
    monkeypatch.setattr(hearing, "label_spans", lambda *a, **k: [])
    r = hearing.hear(_tone([200, 300]), SR)
    assert [lab["label"] for lab in r["labels"]] == ["Female speech, woman speaking", "Speech"]
