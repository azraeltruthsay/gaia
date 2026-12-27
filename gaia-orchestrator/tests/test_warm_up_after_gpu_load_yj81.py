"""yj81.1: after a GPU load the orchestrator sends one throwaway generation,
so her first turn on that GPU doesn't pay the first request's warm-up."""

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
    cm.warmed, cm.replay_result = [], "skipped_stale"

    async def ok(tier, endpoint, state, *a, **k):
        return {"ok": True, "tier": tier}

    async def noop(*a, **k):
        return None

    async def capture(tier, endpoint):
        return {"prefix_tokens": 300, "prefix_text": "..."}

    async def replay(tier, endpoint):
        return {"result": cm.replay_result}

    async def warm(tier, endpoint):
        cm.warmed.append(tier)
        return {"result": "warmed", "elapsed_s": 0.9}

    for name, fn in (("_unload_tier", ok), ("_load_tier_cpu", ok), ("_load_tier_gpu", ok),
                     ("_probe_tier", noop), ("_wait_for_manager_ready", noop),
                     ("_capture_context", capture), ("_replay_context", replay), ("_warm_up", warm)):
        monkeypatch.setattr(cm, name, fn)
    return cm


@pytest.mark.asyncio
async def test_taking_the_gpu_warms_it_up(matrix):
    r = await matrix._run_transition("prime", L.SUBCONSCIOUS, L.CONSCIOUS)
    assert r["ok"] and matrix.warmed == ["prime"] and r["warm_up"]["result"] == "warmed"


@pytest.mark.asyncio
async def test_a_replay_that_ran_already_warmed_it(matrix):
    matrix.replay_result = "replayed"
    r = await matrix._run_transition("core", L.SUBCONSCIOUS, L.CONSCIOUS)
    assert matrix.warmed == [] and "warm_up" not in r


@pytest.mark.asyncio
async def test_going_to_the_cpu_is_not_warmed(matrix):
    await matrix._run_transition("core", L.CONSCIOUS, L.SUBCONSCIOUS)
    assert matrix.warmed == []


@pytest.mark.asyncio
async def test_the_warm_up_is_a_short_unmarked_generation(monkeypatch):
    import gaia_orchestrator.consciousness_matrix as m
    sent = {}

    class Resp:
        status_code = 200

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            sent["url"], sent["json"] = url, json
            return Resp()
    monkeypatch.setattr(m.httpx, "AsyncClient", Client)
    import types
    me = types.SimpleNamespace(_WARM_UP_PROMPT=ConsciousnessMatrix._WARM_UP_PROMPT)
    out = await ConsciousnessMatrix._warm_up(me, "prime", "http://p:0")
    assert out["result"] == "warmed"
    assert sent["url"] == "http://p:0/v1/completions"
    assert sent["json"]["max_tokens"] == 1 and "continuity" not in sent["json"]
    assert len(sent["json"]["prompt"].split()) > 100
