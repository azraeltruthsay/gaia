"""train_core_multimodal: per-row stock format (audio after text) and per-sample
loss masking with the house or the stock answer marker (idr0.7.2)."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import train_core_multimodal as tcm  # noqa: E402

AUDIO = "<|audio|>"
SPECIALS = ["<bos>", "<pad>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>",
            "<|audio>", "<audio|>", AUDIO]


class FakeTokenizer:
    """Specials are single ids, every other character is its own id."""
    bos_token, bos_token_id, pad_token_id = "<bos>", 0, 1

    def __init__(self):
        self.vocab = {s: i for i, s in enumerate(SPECIALS)}
        self._rx = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")

    def _ids(self, text):
        out = []
        for part in self._rx.split(text):
            if part in self.vocab:
                out.append(self.vocab[part])
            else:
                out.extend(1000 + ord(c) for c in part)
        return out

    def __call__(self, text, add_special_tokens=False, **_):
        return {"input_ids": self._ids(text)}

    def convert_tokens_to_ids(self, t):
        return self.vocab.get(t, -1)

    def decode(self, ids):
        inv = {i: s for s, i in self.vocab.items()}
        return "".join(inv.get(i, chr(i - 1000) if i >= 1000 else "?") for i in ids)


class FakeProcessor:
    image_token = "<|image|>"
    audio_token = AUDIO

    def __init__(self):
        self.tokenizer = FakeTokenizer()


@pytest.fixture(autouse=True)
def gemma_house(monkeypatch):
    monkeypatch.setattr(tcm, "CHAT_TEMPLATE", "gemma4")
    monkeypatch.setattr(tcm, "HOUSE_NO_THINK", False)
    monkeypatch.setattr(tcm, "HOUSE_NO_THINK_MIX", None)


def test_stock_audio_after_matches_gemma_template():
    s = tcm.format_audio_prompt("  Transcribe this. ", "hello world", AUDIO, "stock_audio_after")
    assert s == ("<|turn>user\nTranscribe this.<|audio|><turn|>\n"
                 "<|turn>model\n<|channel>thought\n<channel|>hello world<turn|>")


def test_house_audio_unchanged(monkeypatch):
    assert tcm.format_audio_prompt("Q", "A", AUDIO) == \
        "<|turn>user<turn|>\n<|audio|>\nQ\n<|turn>assistant<turn|>\nA<turn|>"
    monkeypatch.setattr(tcm, "HOUSE_NO_THINK", True)
    assert tcm.format_audio_prompt("Q", "A", AUDIO) == \
        "<|turn>user<turn|>\n<|audio|>\nQ\n<|turn>assistant<turn|>\n<|think|>\n\n<|think|>\n\nA<turn|>"


def test_unknown_or_chatml_format_raises(monkeypatch):
    with pytest.raises(ValueError):
        tcm.format_audio_prompt("Q", "A", AUDIO, "stock_audio_before")
    monkeypatch.setattr(tcm, "CHAT_TEMPLATE", "chatml")
    with pytest.raises(ValueError):
        tcm.format_audio_prompt("Q", "A", AUDIO, "stock_audio_after")
    assert tcm._assistant_marker_strings() == ["<|im_start|>assistant"]


def test_answer_start_picks_the_marker_present():
    tok = FakeTokenizer()
    markers = tcm._marker_id_lists(tok)
    assert len(markers) == 2
    house = tok(tcm.format_text_pair("Q", "A"))["input_ids"]
    stock = tok(tcm.format_stock_audio_after("Q", "A", AUDIO))["input_ids"]
    end, which = tcm._answer_start(house, markers)
    # house without the no-think block: the newline after the marker is scored (as before)
    assert which == 0 and tok.decode(house[end:]) == "\nA<turn|>"
    end, which = tcm._answer_start(stock, markers)
    assert which == 1 and tok.decode(stock[end:]) == "A<turn|>"
    assert tcm._answer_start(stock, markers[0]) == (None, None)  # one id list still accepted
    assert tcm._has_scorable_answer(stock, markers)
    assert not tcm._has_scorable_answer(tok(tcm.format_stock_audio_after("Q", "", AUDIO))["input_ids"][:-1], markers)


@pytest.mark.parametrize("think,mix", [(False, None), (True, None), (False, 0.5)])
def test_collator_masks_each_sample_to_its_answer(monkeypatch, think, mix):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(tcm, "HOUSE_NO_THINK", think)
    monkeypatch.setattr(tcm, "HOUSE_NO_THINK_MIX", mix)
    proc = FakeProcessor()
    tok = proc.tokenizer
    texts = [tcm.format_text_pair("Who are you?", "I am here."),
             tok.bos_token + tcm.format_stock_audio_after("Transcribe.", "the words", AUDIO * 5)]
    batch = []
    for t in texts:
        ids = torch.tensor(tok(t)["input_ids"])
        batch.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    out = tcm.MultimodalCollator(proc, tok.pad_token_id)(batch)  # one mixed, padded batch
    scored = [tok.decode([i for i, l in zip(ids.tolist(), lab.tolist()) if l != -100])
              for ids, lab in zip(out["input_ids"], out["labels"])]
    house = "I am here.<turn|>" if (think or mix is not None) else "\nI am here.<turn|>"
    assert scored == [house, "the words<turn|>"]


def test_held_out_ids(tmp_path):
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"heldout_ids": {"speech": ["1272-141231-0021"], "sound": ["esc50_1-2-A-3"], "note": "x"}}))
    ex = tcm._load_excluded_ids(str(m))
    assert ex == {"1272-141231-0021", "esc50_1-2-A-3"}
    assert tcm._is_excluded({"id": "libri_1272-141231-0021"}, ex)
    assert tcm._is_excluded({"id": "x", "audio": "/a/b/esc50_1-2-A-3.wav"}, ex)
    assert not tcm._is_excluded({"id": "libri_248-130697-0026"}, ex)
    assert tcm._load_excluded_ids(None) == set()
