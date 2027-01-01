"""yj81.1: a shift returns once the voice (the mind on the GPU) is ready.

A message that woke her from PARKED waited for the whole wake: Core onto the
GPU, then Prime's CPU copy (the observer), 5-30 s of a 15-98 s wait. A tier
only coming up onto the CPU now finishes behind the shift, under its lock.
"""
from __future__ import annotations

import asyncio

import pytest

from gaia_orchestrator.consciousness_matrix import ConsciousnessLevel as L, ConsciousnessMatrix

@pytest.fixture
def matrix(monkeypatch):
    monkeypatch.setattr(
        ConsciousnessMatrix, "_load_config",
        staticmethod(lambda: {
            "inference_endpoints": {"nano": "http://n:0", "core": "http://c:0", "prime": "http://p:0"},
            "gpu_models": {"nano": "/m/n", "core": "/m/c", "prime": "/m/p"},
            "cpu_models": {"nano": "/m/n.gguf", "core": "/m/c.gguf", "prime": "/m/p.gguf"},
        }),
    )
    cm = ConsciousnessMatrix(lifecycle_machine=None)
    log = []
    gpu = set()
    cm._unload_result = {}

    async def unload(tier, endpoint, state):
        if cm._unload_result.get(tier):
            return cm._unload_result[tier]
        gpu.discard(tier)
        log.append(("unloaded", tier))
        state.actual = L.UNCONSCIOUS
        return {"ok": True}

    async def load_cpu(tier, endpoint, state):
        log.append(("cpu start", tier))
        await asyncio.sleep(0.2)   # Core's slow CPU load
        log.append(("cpu done", tier))
        state.actual = L.SUBCONSCIOUS
        return {"ok": True, "tier": tier}

    async def load_gpu(tier, endpoint, state):
        assert not gpu, f"{tier} loaded onto a GPU still held by {gpu}"
        log.append(("gpu start", tier))
        await asyncio.sleep(0.05)
        gpu.add(tier)
        log.append(("gpu done", tier))
        state.actual = L.CONSCIOUS
        return {"ok": True, "tier": tier}

    async def noop(*a, **k):
        return None

    monkeypatch.setattr(cm, "_unload_tier", unload)
    monkeypatch.setattr(cm, "_load_tier_cpu", load_cpu)
    monkeypatch.setattr(cm, "_load_tier_gpu", load_gpu)
    monkeypatch.setattr(cm, "_probe_tier", noop)
    monkeypatch.setattr(cm, "_wait_for_manager_ready", noop)
    monkeypatch.setattr(cm, "_capture_context", noop)
    monkeypatch.setattr(cm, "_notify_core_refresh_pool", noop)
    cm._log, cm._gpu = log, gpu
    return cm


def _parked(cm):
    cm._tiers["core"].actual = cm._tiers["core"].target = L.SUBCONSCIOUS
    cm._tiers["prime"].actual = cm._tiers["prime"].target = L.UNCONSCIOUS


@pytest.mark.asyncio
async def test_wake_returns_when_core_is_on_the_gpu(matrix):
    _parked(matrix)
    res = await matrix._apply_configuration("awake", sync_lifecycle=False)
    log = matrix._log
    assert matrix._tiers["core"].actual == L.CONSCIOUS
    assert ("gpu done", "core") in log and ("cpu done", "prime") not in log
    assert res["results"]["prime"] == {"ok": True, "tier": "prime", "action": "loading_in_background"}
    await matrix.background_settled()
    assert ("cpu done", "prime") in matrix._log and matrix._tiers["prime"].actual == L.SUBCONSCIOUS
    assert not matrix._background_loads


@pytest.mark.asyncio
async def test_upshift_returns_before_core_finishes_on_the_cpu(matrix):
    matrix._tiers["core"].actual = matrix._tiers["core"].target = L.CONSCIOUS
    matrix._tiers["prime"].actual = matrix._tiers["prime"].target = L.SUBCONSCIOUS
    matrix._gpu.add("core")
    await matrix._apply_configuration("focusing", sync_lifecycle=False)
    assert matrix._tiers["prime"].actual == L.CONSCIOUS
    assert ("cpu done", "core") not in matrix._log
    await matrix.background_settled()
    assert matrix._tiers["core"].actual == L.SUBCONSCIOUS


@pytest.mark.asyncio
async def test_next_shift_waits_for_the_background_load(matrix):
    _parked(matrix)
    await matrix._apply_configuration("awake", sync_lifecycle=False)
    # parked again before Prime finished: its unload waits on Prime's lock
    await matrix._apply_configuration("parked", sync_lifecycle=False)
    log = matrix._log
    assert log.index(("cpu done", "prime")) < log.index(("unloaded", "prime"))
    assert matrix._tiers["prime"].actual == L.UNCONSCIOUS


@pytest.mark.asyncio
async def test_off_switch_keeps_the_old_order(matrix, monkeypatch):
    monkeypatch.setattr(ConsciousnessMatrix, "_VOICE_FIRST", False)
    _parked(matrix)
    res = await matrix._apply_configuration("awake", sync_lifecycle=False)
    assert ("cpu done", "prime") in matrix._log and res["results"]["prime"]["ok"]
    assert "action" not in res["results"]["prime"] or res["results"]["prime"]["action"] != "loading_in_background"


@pytest.mark.asyncio
async def test_a_failed_background_load_is_logged_not_raised(matrix, caplog):
    _parked(matrix)

    async def broken(tier, endpoint, state):
        await asyncio.sleep(0.01)
        return {"ok": False, "error": "out of memory"}

    matrix._load_tier_cpu = broken
    await matrix._apply_configuration("awake", sync_lifecycle=False)
    await matrix.background_settled()
    await asyncio.sleep(0)
    assert any("background load failed" in r.message for r in caplog.records)
