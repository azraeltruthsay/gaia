"""yj81.1 (b): Core's GPU file stays in the page cache while Core isn't on
the GPU, so a wake reads it from memory (7-11 s), not disk (48-52 s)."""
from __future__ import annotations

import os

import pytest

from gaia_orchestrator import warm_keep
from gaia_orchestrator.consciousness_matrix import ConsciousnessLevel as L, ConsciousnessMatrix


def _meminfo(tmp_path, mb):
    p = tmp_path / "meminfo"
    p.write_text(f"MemTotal: 49000000 kB\nMemAvailable: {mb * 1024} kB\n")
    return str(p)


def _gguf(tmp_path, mb=2):
    f = tmp_path / "core-gpu.gguf"
    f.write_bytes(b"\0" * mb * 1024 * 1024)
    return str(f)


def test_only_the_evicted_pages_are_read(tmp_path, monkeypatch):
    page = warm_keep._PAGE
    path = _gguf(tmp_path, 1)
    pages = os.path.getsize(path) // page
    vec = bytes([1] * 10 + [0] * 5 + [1] * (pages - 20) + [0] * 5)
    reads = []
    real_pread = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, off: reads.append((off, n)) or real_pread(fd, n, off))
    res = warm_keep.warm(path, _meminfo(tmp_path, 20000), residency=lambda fd, size: vec)
    assert res["ok"] and res["read_mb"] == 0 and res["missing_before_mb"] == 0   # 10 pages, under a MB
    assert reads == [(10 * page, 5 * page), ((pages - 5) * page, 5 * page)]


def test_a_cached_file_reads_nothing(tmp_path, monkeypatch):
    path = _gguf(tmp_path, 1)
    monkeypatch.setattr(os, "pread", lambda *a: (_ for _ in ()).throw(AssertionError("read")))
    res = warm_keep.warm(path, _meminfo(tmp_path, 20000), residency=lambda fd, size: b"\x01" * (size // warm_keep._PAGE))
    assert res["ok"] and res["read_mb"] == 0


def test_missing_runs():
    assert warm_keep.missing_runs(bytes([0, 0, 1, 0, 1, 1, 0]), page=10) == [(0, 20), (30, 10), (60, 10)]


def test_real_residency_reads_a_real_file(tmp_path):
    path = _gguf(tmp_path, 1)
    fd = os.open(path, os.O_RDONLY)
    try:
        vec = warm_keep.resident_pages(fd, os.path.getsize(path))
    finally:
        os.close(fd)
    assert len(vec) == os.path.getsize(path) // warm_keep._PAGE


def test_short_memory_skips(tmp_path, monkeypatch):
    monkeypatch.setenv("WARM_GPU_FILE_MIN_FREE_MB", "6144")
    res = warm_keep.warm(_gguf(tmp_path), _meminfo(tmp_path, 3000))
    assert not res["ok"] and res["skipped"] == "memory short"


def test_a_model_directory_is_not_warmed(tmp_path):
    (tmp_path / "core").mkdir()
    assert warm_keep.warm(str(tmp_path / "core"))["skipped"] == "not a gguf file"


@pytest.fixture
def matrix(monkeypatch, tmp_path):
    monkeypatch.setattr(
        ConsciousnessMatrix, "_load_config",
        staticmethod(lambda: {
            "inference_endpoints": {"core": "http://c:0", "prime": "http://p:0"},
            "gpu_models": {"core": "/m/c", "prime": "/m/p"},
            "cpu_models": {"core": "/m/c.gguf", "prime": "/m/p.gguf"},
        }),
    )
    cm = ConsciousnessMatrix(lifecycle_machine=None)
    cm._gpu_models["core"] = "/m/core-gpu.gguf"
    cm._warmed = []
    monkeypatch.setattr(warm_keep, "warm", lambda path: cm._warmed.append(path) or {"ok": True})
    monkeypatch.delenv("WARM_GPU_FILE", raising=False)
    monkeypatch.delenv("WARM_GPU_FILE_EVERY_S", raising=False)
    return cm


@pytest.mark.asyncio
async def test_parked_core_warms_its_gpu_file_at_most_every_interval(matrix):
    matrix._tiers["core"].actual = L.SUBCONSCIOUS
    assert await matrix._keep_gpu_file_warm(now=1000.0)
    await matrix._warm_task
    assert await matrix._keep_gpu_file_warm(now=1100.0) is None       # within 300 s
    assert await matrix._keep_gpu_file_warm(now=1301.0)
    await matrix._warm_task
    assert matrix._warmed == ["/m/core-gpu.gguf"] * 2


@pytest.mark.asyncio
async def test_a_refill_still_reading_is_not_started_twice(matrix, monkeypatch):
    import asyncio
    gate = asyncio.Event()

    async def slow():
        await gate.wait()
    matrix._tiers["core"].actual = L.SUBCONSCIOUS
    matrix._warm_task = asyncio.ensure_future(slow())
    assert await matrix._keep_gpu_file_warm(now=5000.0) is None
    gate.set()
    await matrix._warm_task


@pytest.mark.asyncio
async def test_core_on_the_gpu_needs_no_warming(matrix):
    matrix._tiers["core"].actual = L.CONSCIOUS
    assert await matrix._keep_gpu_file_warm(now=1000.0) is None and matrix._warmed == []


@pytest.mark.asyncio
async def test_switched_off(matrix, monkeypatch):
    monkeypatch.setenv("WARM_GPU_FILE", "0")
    matrix._tiers["core"].actual = L.SUBCONSCIOUS
    assert await matrix._keep_gpu_file_warm(now=1000.0) is None and matrix._warmed == []
