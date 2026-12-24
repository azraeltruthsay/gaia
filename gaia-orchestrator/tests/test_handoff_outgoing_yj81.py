"""yj81.1: a tier leaving the GPU isn't replayed into its CPU copy by default.
The replay carried nothing (pilot 0/24) and, at 23 s on the CPU, held the
lifecycle sync back, so the next turn went to that slow, busy copy."""

from __future__ import annotations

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
    cm.replays = []

    async def ok(tier, endpoint, state, *a, **k):
        return {"ok": True, "tier": tier}

    async def noop(*a, **k):
        return None

    async def capture(tier, endpoint):
        return {"prefix_tokens": 300, "prefix_text": "..."}

    async def replay(tier, endpoint):
        cm.replays.append(tier)
        return {"result": "replayed", "prompt_tokens": 2949}

    for name, fn in (("_unload_tier", ok), ("_load_tier_cpu", ok), ("_load_tier_gpu", ok),
                     ("_probe_tier", noop), ("_wait_for_manager_ready", noop),
                     ("_capture_context", capture), ("_replay_context", replay)):
        monkeypatch.setattr(cm, name, fn)
    return cm


@pytest.mark.asyncio
async def test_leaving_the_gpu_skips_the_replay(matrix):
    r = await matrix._run_transition("prime", L.CONSCIOUS, L.SUBCONSCIOUS)
    assert r["ok"] and r["neural_handoff"] == "skipped_outgoing"
    assert matrix.replays == []
    assert matrix._tiers["prime"].last_handoff["result"] == "skipped_outgoing"


@pytest.mark.asyncio
async def test_taking_the_gpu_still_replays(matrix):
    r = await matrix._run_transition("core", L.SUBCONSCIOUS, L.CONSCIOUS)
    assert r["neural_handoff"] == "replayed" and matrix.replays == ["core"]


@pytest.mark.asyncio
async def test_the_old_replay_comes_back_with_the_switch(matrix, monkeypatch):
    monkeypatch.setattr(ConsciousnessMatrix, "_REPLAY_OUTGOING", True)
    r = await matrix._run_transition("prime", L.CONSCIOUS, L.SUBCONSCIOUS)
    assert r["neural_handoff"] == "replayed" and matrix.replays == ["prime"]
