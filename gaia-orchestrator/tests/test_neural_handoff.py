"""gqqd: each gear shift records how its Neural Handoff went, so a failure
is visible (it failed silently for three weeks on gaia_cpp).
yj81: the record carries the replay's usage, the carried text's own length,
and a text too old to carry is skipped as skipped_stale."""
import json
import os
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from gaia_orchestrator.consciousness_matrix import ConsciousnessMatrix, TierState


def _note(captured, replayed):
    st = TierState(tier="core")
    result = {"ok": True}
    ConsciousnessMatrix._note_handoff(st, captured, result, replayed)
    return st, result


def test_replayed():
    st, result = _note({"prefix_tokens": 640, "prefix_text": "..."}, "replayed")
    assert result["neural_handoff"] == "replayed"
    assert st.last_handoff["result"] == "replayed"
    # the capture's prefix_tokens is the old model's live KV, not the text
    assert st.last_handoff["live_kv_tokens"] == 640 and st.last_handoff["tokens"] is None


def test_replay_usage_is_recorded():
    st, _ = _note({"prefix_tokens": 2048, "prefix_text": "..."},
                  {"result": "replayed", "prompt_tokens": 1500, "cached_prefix_tokens": 12,
                   "text_age_s": 30.0, "text_age_from": "new_text", "elapsed_s": 4.2})
    h = st.to_dict()["last_handoff"]
    assert h["result"] == "replayed"
    assert h["tokens"] == 1500 and h["cached_prefix_tokens"] == 12
    assert h["live_kv_tokens"] == 2048 and h["text_age_s"] == 30.0 and h["elapsed_s"] == 4.2


def test_skipped_stale_is_recorded_and_not_replayed():
    st, result = _note({"prefix_tokens": 10, "prefix_text": "x"},
                       {"result": "skipped_stale", "text_age_s": 86400.0})
    assert result["neural_handoff"] == "skipped_stale"
    assert st.last_handoff["result"] == "skipped_stale"


def test_capture_failed_is_recorded():
    st, _ = _note(None, "")
    assert st.last_handoff["result"] == "capture_failed"


def test_nothing_held_is_not_a_failure():
    st, _ = _note({}, "")
    assert st.last_handoff["result"] == "nothing_held"


def test_replay_failed_is_recorded():
    st, _ = _note({"prefix_tokens": 10, "prefix_text": "x"}, "replay_failed")
    assert st.last_handoff["result"] == "replay_failed"


def test_matrix_shows_it():
    st, _ = _note(None, "")
    assert st.to_dict()["last_handoff"]["result"] == "capture_failed"


def test_torch_target_keeping_its_own_prefix_is_not_a_failure():
    st, _ = _note({"prefix_tokens": 90, "prefix_text": "<|im_start|>..."}, "own_prefix")
    assert st.last_handoff["result"] == "own_prefix"


# ── the replay itself (yj81) ─────────────────────────────────────────────

class _Resp:
    def __init__(self, data, code=200):
        self.status_code = code
        self._data = data
        self.text = json.dumps(data)

    def json(self):
        return self._data


def _client(health, completion):
    client = MagicMock()
    client.get = AsyncMock(return_value=_Resp(health))
    client.post = AsyncMock(return_value=_Resp(completion))
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=client)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm, client


def _matrix(tmp_path, monkeypatch, health=None, completion=None):
    import gaia_orchestrator.consciousness_matrix as cmod
    cm, client = _client(health or {"backend": "cpp"},
                         completion or {"choices": [{"text": "."}],
                                        "usage": {"prompt_tokens": 1200, "completion_tokens": 1,
                                                  "cached_prefix_tokens": 40}})
    monkeypatch.setattr(cmod.httpx, "AsyncClient", lambda **k: cm)
    monkeypatch.setattr(ConsciousnessMatrix, "_HANDOFF_DIR", str(tmp_path / "kvcache"))
    monkeypatch.setattr(ConsciousnessMatrix, "_CONTINUITY_DIR", str(tmp_path / "continuity"))
    return ConsciousnessMatrix(lifecycle_machine=None), client


def _write(tmp_path, **ctx):
    p = tmp_path / "kvcache" / "core" / "handoff_context.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    p.write_text(json.dumps({"segments": {}, "prefix_text": "hello", "prefix_tokens": 5,
                             "captured_at": now, "text_at": now, **ctx}))


@pytest.mark.asyncio
async def test_replay_returns_its_usage(tmp_path, monkeypatch):
    m, client = _matrix(tmp_path, monkeypatch)
    _write(tmp_path)
    out = await m._replay_context("core", "http://core")
    assert out["result"] == "replayed"
    assert out["prompt_tokens"] == 1200 and out["cached_prefix_tokens"] == 40
    assert client.post.await_count == 1


@pytest.mark.asyncio
async def test_old_text_in_a_fresh_capture_is_skipped(tmp_path, monkeypatch):
    m, client = _matrix(tmp_path, monkeypatch)
    _write(tmp_path, text_at=time.time() - 3 * 86400, text_at_from="continuity_file")
    out = await m._replay_context("core", "http://core")
    assert out["result"] == "skipped_stale"
    assert out["text_age_s"] > 86400 and out["text_age_from"] == "continuity_file"
    client.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_text_age_limit_is_configurable(tmp_path, monkeypatch):
    m, client = _matrix(tmp_path, monkeypatch)
    monkeypatch.setattr(ConsciousnessMatrix, "_MAX_TEXT_AGE_S", 7200.0)
    _write(tmp_path, text_at=time.time() - 3600)
    assert (await m._replay_context("core", "http://core"))["result"] == "replayed"


@pytest.mark.asyncio
async def test_stale_capture_file_is_skipped_not_failed(tmp_path, monkeypatch):
    m, client = _matrix(tmp_path, monkeypatch)
    _write(tmp_path, captured_at=time.time() - 3600)
    out = await m._replay_context("core", "http://core")
    assert out["result"] == "skipped_stale"
    client.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_capture_dates_text_it_has_seen_before(tmp_path, monkeypatch):
    m, _ = _matrix(tmp_path, monkeypatch)
    import gaia_orchestrator.consciousness_matrix as cmod
    export = {"ok": True, "prefix_text": "an old prompt", "prefix_tokens": 900,
              "segments": {}, "segment_count": 0, "source": "gaia_cpp:conversation"}
    cm, client = _client({}, export)
    monkeypatch.setattr(cmod.httpx, "AsyncClient", lambda **k: cm)
    # first capture: new text, counted as current
    await m._capture_context("core", "http://core")
    p = tmp_path / "kvcache" / "core" / "handoff_context.json"
    first = json.loads(p.read_text())
    assert first["text_at_from"] == "new_text"
    # pretend that capture was two days ago; the same text comes back
    first["text_seen"] = {k: v - 2 * 86400 for k, v in first["text_seen"].items()}
    p.write_text(json.dumps(first))
    await m._capture_context("core", "http://core")
    second = json.loads(p.read_text())
    assert second["text_at_from"] == "seen_before"
    assert time.time() - second["text_at"] > 86400


@pytest.mark.asyncio
async def test_capture_dates_text_from_a_saved_continuity_prompt(tmp_path, monkeypatch):
    m, _ = _matrix(tmp_path, monkeypatch)
    import gaia_orchestrator.consciousness_matrix as cmod
    cont = tmp_path / "continuity"
    cont.mkdir()
    f = cont / "core-cpu.prompt.txt"
    f.write_text("restored prompt", encoding="utf-8")
    old = time.time() - 5 * 86400
    os.utime(f, (old, old))
    export = {"ok": True, "prefix_text": "restored prompt", "prefix_tokens": 0,
              "segments": {}, "segment_count": 0, "source": "gaia_cpp:conversation"}
    cm, _ = _client({}, export)
    monkeypatch.setattr(cmod.httpx, "AsyncClient", lambda **k: cm)
    await m._capture_context("core", "http://core")
    saved = json.loads((tmp_path / "kvcache" / "core" / "handoff_context.json").read_text())
    assert saved["text_at_from"] == "continuity_file"
    assert abs(saved["text_at"] - old) < 2


@pytest.mark.asyncio
async def test_engine_prompt_time_wins(tmp_path, monkeypatch):
    m, _ = _matrix(tmp_path, monkeypatch)
    import gaia_orchestrator.consciousness_matrix as cmod
    at = time.time() - 120
    export = {"ok": True, "prefix_text": "p", "prefix_tokens": 1, "prompt_at": at,
              "segments": {}, "segment_count": 0}
    cm, _ = _client({}, export)
    monkeypatch.setattr(cmod.httpx, "AsyncClient", lambda **k: cm)
    await m._capture_context("core", "http://core")
    saved = json.loads((tmp_path / "kvcache" / "core" / "handoff_context.json").read_text())
    assert saved["text_at_from"] == "engine" and saved["text_at"] == at
