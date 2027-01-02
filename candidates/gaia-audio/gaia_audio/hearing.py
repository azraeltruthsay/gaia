"""Her hearing sense: what a clip measurably is, as a line she can read.

Core's audio tower was trained on speech. Asked about a dog, rain or a siren
it answered "white noise", "brown noise" or "silence" every time, and stock
Gemma 4 called nearly everything a siren (2026-11-17). So the machine does
the part a model can't: it measures the clip (length, loudness, silence,
separate sounds, tone or noise, pitches and how they move) and names it with
an AudioSet classifier (AST, 527 classes). Core gets the result as plain
facts beside the audio, like a heads-up display, and listens for the rest.

measure() is numpy/scipy only. classify() loads the classifier on first use
(CPU, a fraction of a second for a few seconds of audio) and returns [] if
it can't.

2027-01-01 (idr0.7.3): the namer is CLAP (laion/clap-htsat-unfused, an
audio-text model) when it's on disk, AST otherwise. Measured on all 2000
ESC-50 clips with AudioSet's 527 names: right first guess 77% vs AST's 69%,
her 20 speech clips all called speech, no non-vocal sound called speech (AST
19), tones/noise/silence all named. Being audio-text, it also scores words
she chooses ("a door?") against the clip, and names each separate sound
with its time in the clip.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np

logger = logging.getLogger("GAIA.Audio.Hearing")

AST_MODEL_DIR = os.environ.get("HEARING_CLASSIFIER", "/models/ast-audioset")
SOUND_MODEL_DIR = os.environ.get("HEARING_SOUND_MODEL", "/models/clap-htsat-unfused")
# LAION's training template: on ESC-50, 89% vs 83% for "the sound of X"
# (which called every sheep a cow).
_TEMPLATE = "This is a sound of {}."
# HEARING_NAMES_FIRST=0: the measured facts lead, as before 2027-01-01.
_NAMES_FIRST = os.environ.get("HEARING_NAMES_FIRST", "1") == "1"
_SECOND_NAME_MIN = float(os.environ.get("HEARING_SECOND_NAME_MIN", "0.15"))
_NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Frame sizes at 16 kHz (scaled for other rates).
_FRAME_S = 0.05      # loudness frames
_SILENT_DB = -50.0   # a frame below this is silent
_GAP_S = 0.06        # a gap shorter than this doesn't split a sound
_MIN_SOUND_S = 0.03


def note_name(freq: float) -> str:
    if freq <= 0:
        return ""
    n = int(round(12 * np.log2(freq / 440.0) + 69))
    return f"{_NOTES[n % 12]}{n // 12 - 1}"


def _db(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-10)))


def _frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _sounds(frame_db: np.ndarray, hop_s: float) -> list[tuple[float, float]]:
    """(start, end) seconds of each separate sound."""
    active = frame_db > max(_SILENT_DB, float(frame_db.max()) - 35.0)
    runs: list[list[int]] = []
    for i, a in enumerate(active):
        if a:
            if runs and i - runs[-1][1] <= max(1, int(_GAP_S / hop_s)):
                runs[-1][1] = i
            else:
                runs.append([i, i])
    out = [(s * hop_s, (e + 1) * hop_s) for s, e in runs]
    return [(s, e) for s, e in out if e - s >= _MIN_SOUND_S]


def _spectrum(x: np.ndarray, sr: int, n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean power spectrum over the loud frames, and its frequencies."""
    fr = _frames(x, n_fft, n_fft // 4) * np.hanning(n_fft)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    keep = fr[rms >= rms.max() * 0.1] if rms.max() > 0 else fr
    power = (np.abs(np.fft.rfft(keep, axis=1)) ** 2).mean(axis=0)
    return power, np.fft.rfftfreq(n_fft, 1.0 / sr)


def _fundamentals(power: np.ndarray, freqs: np.ndarray) -> list[float]:
    """The distinct tones in a spectrum, harmonics folded into their fundamental."""
    from scipy.signal import find_peaks

    band = (freqs >= 40) & (freqs <= 5000)
    p_db = 10 * np.log10(power + 1e-20)
    p_db[~band] = p_db[band].min() if band.any() else p_db.min()
    peaks, props = find_peaks(p_db, prominence=12, height=p_db[band].max() - 30)
    order = np.argsort(props["peak_heights"])[::-1][:8]
    cands = sorted(float(freqs[peaks[i]]) for i in order)
    fund: list[float] = []
    for f in cands:
        if any(abs(f / g - round(f / g)) < 0.03 and round(f / g) >= 2 for g in fund):
            continue
        fund.append(f)
    return fund[:5]


def _peakiness(power: np.ndarray, freqs: np.ndarray, fund: list[float]) -> float:
    """Share of the power within the fundamentals and their harmonics.
    Steady tones measure 0.93-1.0; natural sounds at most ~0.65."""
    band = (freqs >= 60) & (freqs <= 7000)
    total = float(power[band].sum())
    if not fund or total <= 0:
        return 0.0
    near = np.zeros_like(freqs, dtype=bool)
    for g in fund:
        for k in range(1, 9):
            near |= np.abs(freqs - k * g) <= max(12.0, 0.01 * k * g)
    return float(power[band & near].sum() / total)


def _pitch_track(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Per short frame: dominant frequency (parabolic-interpolated) and how
    much of the frame's power sits at that one peak. Returns (f0, focus, hop_s)."""
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 8
    fr = _frames(x, n_fft, hop)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    spec = np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    spec[:, freqs < 60] = 0
    k = spec.argmax(axis=1)
    k = np.clip(k, 1, spec.shape[1] - 2)
    rows = np.arange(len(k))
    a, b, c = (np.log(spec[rows, k - 1] + 1e-20), np.log(spec[rows, k] + 1e-20),
               np.log(spec[rows, k + 1] + 1e-20))
    shift = 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) > 1e-12, a - 2 * b + c, 1e-12)
    f0 = (k + np.clip(shift, -0.5, 0.5)) * (sr / n_fft)
    window = np.zeros_like(spec)
    for d in (-3, -2, -1, 0, 1, 2, 3):
        idx = np.clip(k + d, 0, spec.shape[1] - 1)
        window[rows, idx] = spec[rows, idx]
    focus = window.sum(axis=1) / (spec.sum(axis=1) + 1e-20)
    quiet = rms < rms.max() * 0.1
    f0[quiet] = 0
    focus[quiet] = 0
    return f0, focus, hop / sr


def _movement(track: np.ndarray, hop_s: float) -> str:
    t = track[track > 0]
    if len(t) < 8:
        return ""
    cents = 1200 * np.log2(t / np.median(t))
    # Vibrato first: a wobble around a centre, several times a second. A
    # straight sweep crosses its own trend line once or twice, not often.
    trend = np.polyval(np.polyfit(np.arange(len(cents)), cents, 2), np.arange(len(cents)))
    resid = cents - trend
    crossings = int(np.sum(np.diff(np.sign(resid)) != 0))
    rate = crossings / 2 / (len(t) * hop_s)
    if resid.std() > 15 and 3.0 <= rate <= 10.0:
        if resid.std() > 150:   # a swing of semitones, not a singer's vibrato
            return (f"pitch swings up and down between about {np.percentile(t, 5):.0f} and "
                    f"{np.percentile(t, 95):.0f} Hz, {rate:.0f} times a second")
        return (f"pitch wobbles about ±{resid.std() * 1.4:.0f} cents around {np.median(t):.0f} Hz, "
                f"{rate:.0f} times a second (vibrato)")
    q = max(2, len(t) // 5)
    start, end = float(np.median(t[:q])), float(np.median(t[-q:]))
    top = float(np.percentile(t[q:-q], 95)) if len(t) > 2 * q else max(start, end)
    if top > 1.12 * max(start, end):
        return f"pitch rises from {start:.0f} Hz to about {top:.0f} Hz, then falls back to {end:.0f} Hz"
    semis = 12 * np.log2(end / start)
    if semis > 1:
        return f"pitch rises from {start:.0f} Hz to {end:.0f} Hz"
    if semis < -1:
        return f"pitch falls from {start:.0f} Hz to {end:.0f} Hz"
    return "pitch holds steady"


def measure(audio: np.ndarray, sr: int = 16000) -> dict[str, Any]:
    """What the clip measurably is. audio: mono float in [-1, 1]."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    dur = len(x) / float(sr) if sr else 0.0
    m: dict[str, Any] = {"duration_s": round(dur, 2)}
    if len(x) == 0:
        m["silent"] = True
        return m
    peak = float(np.abs(x).max())
    m["rms_dbfs"] = round(_db(float(np.sqrt((x ** 2).mean()))), 1)
    m["peak_dbfs"] = round(_db(peak), 1)
    m["clipped"] = bool(np.mean(np.abs(x) >= 0.99) > 0.001)

    size = max(1, int(_FRAME_S * sr))
    hop = max(1, size // 2)
    fdb = np.array([_db(float(np.sqrt((f ** 2).mean()))) for f in _frames(x, size, hop)])
    if fdb.max() < _SILENT_DB:
        m["silent"] = True
        return m
    m["silent"] = False
    sounds = _sounds(fdb, hop / sr)
    m["sounds"] = len(sounds)
    m["sound_spans"] = [[round(s, 2), round(e, 2)] for s, e in sounds[:12]]
    m["sound_time_s"] = round(sum(e - s for s, e in sounds), 2)

    n_fft = 4096 if sr >= 16000 else 2048
    power, freqs = _spectrum(x, sr, n_fft)
    band = (freqs >= 100) & (freqs <= min(7000, sr / 2 - 1))
    pb = power[band] + 1e-20
    flat = float(np.exp(np.mean(np.log(pb))) / np.mean(pb))
    slope = float(np.polyfit(np.log2(freqs[band]), 10 * np.log10(pb), 1)[0])
    fund = _fundamentals(power, freqs)
    peaky = _peakiness(power, freqs, fund)
    m.update(flatness=round(flat, 3), slope_db_per_octave=round(slope, 1), peakiness=round(peaky, 2))

    f0, focus, hop_s = _pitch_track(x, sr)
    voiced = focus[focus > 0]
    focused = float(np.mean(voiced > 0.6)) if len(voiced) else 0.0
    on = f0 > 0
    steps = np.abs(np.diff(np.log2(np.where(on, f0, 1.0))))[on[1:] & on[:-1]]
    smooth = float(np.mean(steps < 0.06)) if len(steps) else 0.0
    m["tonal"] = False
    if peaky >= 0.85 and fund:
        # A steady tone or chord: the notes are worth naming.
        m["tonal"] = True
        m["tones_hz"] = [round(f, 1) for f in fund]
        m["notes"] = [note_name(f) for f in fund]
        m["movement"] = "pitch holds steady"
        if flat > 0.02:
            m["noise_under"] = True   # a tone with hiss under it (pure tones: 0.000)
    elif focused >= 0.6 and smooth >= 0.85:
        # One clear pitch that moves (a sweep, vibrato, a siren): say how.
        m["tonal"] = True
        m["movement"] = _movement(np.where(focus > 0.6, f0, 0), hop_s)
    elif flat > 0.25 or (flat > 0.1 and peaky < 0.45):
        m["noise_colour"] = ("flat, white-like" if slope > -1.5 else
                             "low-heavy, pink/brown-like" if slope < -4.0 else "pink-like")
    return m


# ── Classifier ───────────────────────────────────────────────────────────

_clf_lock = threading.Lock()
_clf: tuple | None = None
_clf_failed = False


def _classifier():
    global _clf, _clf_failed
    if _clf is not None or _clf_failed:
        return _clf
    with _clf_lock:
        if _clf is None and not _clf_failed:
            try:
                import torch
                from transformers import ASTFeatureExtractor, ASTForAudioClassification
                fe = ASTFeatureExtractor.from_pretrained(AST_MODEL_DIR)
                model = ASTForAudioClassification.from_pretrained(AST_MODEL_DIR).eval()
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
                _clf = (fe, model)
                logger.info("Hearing: AudioSet classifier loaded from %s", AST_MODEL_DIR)
            except Exception as e:
                _clf_failed = True
                logger.warning("Hearing: classifier unavailable (%s); measuring only", e)
    return _clf


# ── CLAP: an audio-text model (idr0.7.3) ─────────────────────────────────

_clap_lock = threading.Lock()
_clap_obj: dict | None = None
_clap_failed = False
_CLAP_SR = 48000
_CLAP_WIN_S = 10.0


def _vec(out):
    """transformers 4 returns the embedding, 5 an output object holding it."""
    return out if hasattr(out, "shape") else out.pooler_output


def _clap():
    global _clap_obj, _clap_failed
    if _clap_obj is not None or _clap_failed:
        return _clap_obj
    with _clap_lock:
        if _clap_obj is None and not _clap_failed:
            try:
                import json

                import torch
                from transformers import ClapModel, ClapProcessor
                if not os.path.isdir(SOUND_MODEL_DIR):
                    raise FileNotFoundError(SOUND_MODEL_DIR)
                proc = ClapProcessor.from_pretrained(SOUND_MODEL_DIR)
                model = ClapModel.from_pretrained(SOUND_MODEL_DIR).eval()
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
                with open(os.path.join(SOUND_MODEL_DIR, "audioset_labels.json")) as f:
                    vocab = json.load(f)
                obj = {"proc": proc, "model": model, "vocab": vocab,
                       "scale": float(model.logit_scale_a.exp().detach())}
                _clap_obj = obj
                obj["text"] = _clap_text(vocab)
                logger.info("Hearing: CLAP loaded from %s (%d names)", SOUND_MODEL_DIR, len(vocab))
            except Exception as e:
                _clap_failed = True
                _clap_obj = None
                logger.warning("Hearing: CLAP unavailable (%s); AST names the sound", e)
    return _clap_obj


def _clap_text(names: list[str]):
    import torch
    c = _clap_obj
    texts = [_TEMPLATE.format(n) for n in names]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = c["proc"](text=texts[i:i + 64], return_tensors="pt", padding=True)
            out.append(_vec(c["model"].get_text_features(**enc)))
    return torch.nn.functional.normalize(torch.cat(out), dim=-1)


def _to_rate(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr == target:
        return x
    from scipy.signal import resample_poly
    g = np.gcd(int(sr), target)
    return resample_poly(x, target // g, int(sr) // g).astype(np.float32)


def _clap_audio(x48: np.ndarray):
    """One normalized embedding per ~10 s window (at most 6)."""
    import torch
    c = _clap_obj
    win = int(_CLAP_SR * _CLAP_WIN_S)
    chunks = [x48[i:i + win] for i in range(0, max(1, len(x48)), win)][:6]
    chunks = [ch for ch in chunks if len(ch) >= _CLAP_SR // 10] or [x48]
    with torch.no_grad():
        enc = c["proc"](audio=chunks, sampling_rate=_CLAP_SR, return_tensors="pt")
        a = _vec(c["model"].get_audio_features(**enc))
    return torch.nn.functional.normalize(a, dim=-1)


def _clap_probs(a, text):
    """Each window's distribution over the names; a name's best window wins."""
    import torch
    p = torch.softmax(_clap_obj["scale"] * (a @ text.T), dim=-1)
    return p.max(dim=0).values


def _clap_classify(audio, sr, top, min_score) -> list[dict]:
    import torch
    c = _clap()
    best = _clap_probs(_clap_audio(_to_rate(audio, sr, _CLAP_SR)), c["text"])
    vals, idx = torch.topk(best, k=min(top, best.numel()))
    return [{"label": c["vocab"][int(i)], "score": round(float(v), 2)}
            for v, i in zip(vals, idx) if float(v) >= min_score]


def ask(audio: np.ndarray, sr: int, words: list[str]) -> list[dict]:
    """How well each of her words fits the clip, scored among AudioSet's
    names plus her words: probability and rank (1 = best fit of all)."""
    import torch
    c = _clap()
    words = [w.strip() for w in (words or []) if w and w.strip()][:8]
    if c is None or not words:
        return []
    text = torch.cat([c["text"], _clap_text(words)])
    best = _clap_probs(_clap_audio(_to_rate(audio, sr, _CLAP_SR)), text)
    order = torch.argsort(best, descending=True).tolist()
    rank = {j: r + 1 for r, j in enumerate(order)}
    n = len(c["vocab"])
    return [{"words": w, "score": round(float(best[n + k]), 3), "rank": rank[n + k], "of": int(best.numel())}
            for k, w in enumerate(words)]


# AudioSet's names for a voice speaking. Speech named piece by piece only
# adds noise (a read sentence came back as "Speech synthesizer 2.7-4.2 s"),
# so a clip that is speech as a whole gets no sound-by-sound names.
SPEECH_NAMES = frozenset({"Speech", "Male speech, man speaking", "Female speech, woman speaking",
                          "Child speech, kid speaking", "Conversation", "Narration, monologue",
                          "Babbling", "Speech synthesizer", "Whispering"})
_SPAN_MIN_S = 0.4
_SPAN_MIN_SCORE = 0.2


def label_spans(audio: np.ndarray, sr: int, spans: list) -> list[dict]:
    """The separate sounds measure() found, each named on its own (up to 6;
    adjacent sounds with the same name are merged)."""
    import torch
    c = _clap()
    if c is None:
        return []
    x = _to_rate(audio, sr, _CLAP_SR)
    todo = [(s, e) for s, e in spans if e - s >= _SPAN_MIN_S][:6]
    if len(todo) < 2:
        return []
    out: list[dict] = []
    for s, e in todo:
        seg = x[int(s * _CLAP_SR):int(e * _CLAP_SR)]
        p = _clap_probs(_clap_audio(seg), c["text"])
        v, i = torch.max(p, dim=0)
        if float(v) < _SPAN_MIN_SCORE:
            continue
        lab = c["vocab"][int(i)]
        if out and out[-1]["label"] == lab:
            out[-1]["end"] = round(float(e), 2)
            out[-1]["score"] = max(out[-1]["score"], round(float(v), 2))
        else:
            out.append({"label": lab, "start": round(float(s), 2), "end": round(float(e), 2),
                        "score": round(float(v), 2)})
    return out


def classify(audio: np.ndarray, sr: int = 16000, top: int = 5, min_score: float = 0.1) -> list[dict]:
    """AudioSet names with their scores, best first: CLAP when it's on disk,
    else AST (sigmoid scores)."""
    if _clap() is not None:
        try:
            return _clap_classify(audio, sr, top, min_score)
        except Exception as e:
            logger.warning("Hearing: CLAP failed on this clip (%s); AST names it", e)
    clf = _classifier()
    if clf is None:
        return []
    import torch
    fe, model = clf
    x = np.asarray(audio, dtype=np.float32)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = np.gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    # AST takes ~10 s windows; score each and keep each label's best.
    win = 16000 * 10
    chunks = [x[i:i + win] for i in range(0, max(1, len(x)), win)][:6] or [x]
    best = None
    with torch.no_grad():
        for c in chunks:
            if len(c) < 1600:
                continue
            inputs = fe(c, sampling_rate=16000, return_tensors="pt")
            p = torch.sigmoid(model(**inputs).logits[0])
            best = p if best is None else torch.maximum(best, p)
    if best is None:
        return []
    vals, idx = torch.topk(best, k=min(top, best.numel()))
    labels = model.config.id2label
    return [{"label": labels[int(i)], "score": round(float(v), 2)}
            for v, i in zip(vals, idx) if float(v) >= min_score]


# ── The line she reads ───────────────────────────────────────────────────

def _loudness(db: float) -> str:
    return ("very quiet" if db < -45 else "quiet" if db < -32 else
            "moderate" if db < -20 else "loud" if db < -10 else "very loud")


def hud_line(m: dict, labels: list[dict], spans: list[dict] | None = None,
             asked: list[dict] | None = None) -> str:
    """Declarative facts, no instructions (Core accepts facts, not "you feel")."""
    dur = m.get("duration_s", 0)
    if m.get("silent"):
        return f"Your hearing measured this clip: {dur:.1f} s of silence (nothing above {_SILENT_DB:.0f} dBFS)."
    parts = [f"{dur:.1f} s", f"{_loudness(m['rms_dbfs'])} ({m['rms_dbfs']:.0f} dBFS)"]
    if m.get("clipped"):
        parts.append("clipped (distorted at full scale)")
    n = m.get("sounds", 0)
    if n > 1:
        parts.append(f"{n} separate sounds" if n <= 12 else "many separate sounds")
    elif n == 1 and m.get("sound_time_s", dur) < 0.5 * dur:
        parts.append(f"one sound, {m['sound_time_s']:.1f} s long")
    if m.get("tonal"):
        tones = m.get("tones_hz", [])
        if tones:
            named = ", ".join(f"{f:.0f} Hz ({nm})" for f, nm in zip(tones, m.get("notes", [])))
            parts.append(f"one steady tone at {named}" if len(tones) == 1
                         else f"{len(tones)} tones at once (a chord): {named}")
            if m.get("noise_under"):
                parts.append("with noise under the tone")
        elif m.get("movement"):
            parts.append(f"one clear pitch; {m['movement']}")
    elif m.get("noise_colour"):
        parts.append(f"broadband noise ({m['noise_colour']})")
    if labels and _NAMES_FIRST:
        # idr0.7.3, measured 2027-01-01 on 50 held-out ESC-50 clips (Core):
        # led by the measurements, her answer named the sound 29/50 and
        # invented a "pure tone at 1760 Hz" 11 times (her curriculum's tone
        # items); led by the names, 39/50 and none. So the names lead, and of
        # the measurements only what the names can't say: tones and counts.
        line = "Your hearing named this clip: " + ", ".join(
            f"{lab['label']} ({lab['score']:.2f})" for lab in labels) + "."
        extra = [p for p in parts[2:] if "tone" in p or "pitch" in p or "separate sounds" in p
                 or p.startswith("with noise")]
        if extra:
            line += " Measured: " + "; ".join(extra) + "."
    else:
        line = "Your hearing measured this clip: " + "; ".join(parts) + "."
        if labels:
            line += " Sounds like: " + ", ".join(f"{lab['label']} ({lab['score']:.2f})" for lab in labels) + "."
    if spans:
        line += " Sound by sound: " + ", ".join(
            f"{sp['label']} {sp['start']:.1f}-{sp['end']:.1f} s" for sp in spans) + "."
    if asked:
        line += " Asked about: " + ", ".join(
            f"{a['words']} ({a['score']:.2f}, {_ordinal(a['rank'])} best fit of {a['of']})" for a in asked) + "."
    return line


def _ordinal(n: int) -> str:
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def hear(audio: np.ndarray, sr: int = 16000, with_labels: bool = True,
         ask_about: list[str] | None = None) -> dict[str, Any]:
    m = measure(audio, sr)
    labels: list[dict] = []
    spans: list[dict] = []
    asked: list[dict] = []
    if not m.get("silent"):
        if with_labels:
            # 7gl4: a name after the first needs a real score; a speech clip
            # whose line added "Bow-wow (0.12)" got "...followed by a dog".
            labels = classify(audio, sr)
            labels = labels[:1] + [lab for lab in labels[1:] if lab["score"] >= _SECOND_NAME_MIN]
            try:
                if not (labels and labels[0]["label"] in SPEECH_NAMES):
                    spans = label_spans(audio, sr, m.get("sound_spans", []))
            except Exception as e:
                logger.warning("Hearing: naming sound by sound failed (%s)", e)
        if ask_about:
            try:
                asked = ask(audio, sr, ask_about)
            except Exception as e:
                logger.warning("Hearing: asking about %r failed (%s)", ask_about, e)
    return {"measured": m, "labels": labels, "spans": spans, "asked": asked,
            "hud": hud_line(m, labels, spans, asked)}
