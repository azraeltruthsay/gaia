"""GPU engines run in a child process so unload frees the CUDA context (8xr4.28.6)."""
import os

import numpy as np
import pytest

from gaia_audio.gpu_worker import GPUWorker
from gaia_audio.stt_engine import STTEngine
from gaia_audio.tts_engine import PrimeSpeaker

FAKE = "tests._fake_gpu_engine:FakeEngine"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_start_call_stop_ends_the_child():
    w = GPUWorker(FAKE, {}, name="t")
    assert not w.alive and w.vram_mb == 0
    w.start()
    try:
        assert w.alive and w.vram_mb == 123
        pid = w.call("pid")
        assert pid != os.getpid()
        assert w.call("echo", np.arange(3), scale=2)["x"].tolist() == [0, 2, 4]
    finally:
        w.stop()
    assert not w.alive and w.vram_mb == 0
    assert not _pid_alive(pid)


def test_start_twice_keeps_one_child():
    w = GPUWorker(FAKE, {}, name="t")
    w.start()
    try:
        pid = w.call("pid")
        w.start()
        assert w.call("pid") == pid
    finally:
        w.stop()


def test_load_failure_is_raised_and_leaves_nothing_running():
    w = GPUWorker(FAKE, {"fail_load": True}, name="t")
    with pytest.raises(RuntimeError, match="no such model"):
        w.start()
    assert not w.alive


def test_method_error_is_raised_and_worker_keeps_serving():
    w = GPUWorker(FAKE, {}, name="t")
    w.start()
    try:
        with pytest.raises(RuntimeError, match="KeyError"):
            w.call("boom")
        assert w.call("echo", 2) == {"x": 2}
    finally:
        w.stop()


def test_child_crash_marks_worker_unloaded():
    w = GPUWorker(FAKE, {}, name="t")
    w.start()
    with pytest.raises(RuntimeError, match="died"):
        w.call("crash")
    assert not w.alive
    with pytest.raises(RuntimeError, match="not loaded"):
        w.call("echo", 1)
    w.stop()  # harmless after a crash


def test_stop_without_start_is_harmless():
    GPUWorker(FAKE, {}, name="t").stop()


def test_stt_on_gpu_uses_a_worker_by_default(monkeypatch):
    monkeypatch.delenv("AUDIO_GPU_SUBPROCESS", raising=False)
    eng = STTEngine(model_path="/nonexistent", device="auto")
    assert eng._worker is not None
    assert not eng.loaded and eng.vram_mb == 0
    with pytest.raises(RuntimeError, match="not loaded"):
        eng.transcribe_sync(np.zeros(160, dtype=np.float32))
    eng.unload()  # no-op when never loaded


def test_stt_worker_can_be_disabled_and_cpu_never_uses_one(monkeypatch):
    monkeypatch.setenv("AUDIO_GPU_SUBPROCESS", "0")
    assert STTEngine(model_path="/x", device="cuda:0")._worker is None
    monkeypatch.delenv("AUDIO_GPU_SUBPROCESS")
    assert STTEngine(model_path="/x", device="cpu")._worker is None


def test_stt_child_is_built_in_process(monkeypatch):
    monkeypatch.delenv("AUDIO_GPU_SUBPROCESS", raising=False)
    eng = STTEngine(model_path="/m", device="auto")
    assert eng._worker.factory == "gaia_audio.stt_engine:STTEngine"
    assert eng._worker.kwargs["subprocess"] is False
    child = STTEngine(**eng._worker.kwargs)
    assert child._worker is None  # no worker inside the worker


def test_prime_speaker_uses_a_worker(monkeypatch):
    monkeypatch.delenv("AUDIO_GPU_SUBPROCESS", raising=False)
    ps = PrimeSpeaker(model_path="/m")
    assert ps._worker is not None and ps._worker.kwargs["subprocess"] is False
    assert not ps.loaded and ps.vram_mb == 0
    with pytest.raises(RuntimeError, match="not loaded"):
        ps.synthesize_sync("hello")
