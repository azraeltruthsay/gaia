"""2026-12-18: with maintenance mode on (Azrael using the GPU), a Discord
message still loaded Prime: gaia-core's /gpu/wake was refused, so it fell
back to /consciousness/focusing, which didn't check. Now the shift routes
refuse too, unless forced."""
from __future__ import annotations

import asyncio
import json

import pytest

from gaia_orchestrator import main as orch_main
from gaia_orchestrator.consciousness_matrix import ConsciousnessLevel


class FakeMatrix:
    def __init__(self):
        self.calls = []

    async def focusing(self):
        self.calls.append("focusing")

    async def awake(self):
        self.calls.append("awake")

    async def set_target(self, tier, level):
        self.calls.append((tier, level))
        return {"ok": True}


@pytest.fixture
def matrix(monkeypatch):
    m = FakeMatrix()
    monkeypatch.setattr(orch_main, "_consciousness_matrix", m)
    return m


def _maintenance(monkeypatch, on):
    import gaia_common.utils.maintenance as mt
    monkeypatch.setattr(mt, "is_maintenance_active", lambda: on)


async def _settle():
    await asyncio.sleep(0)


def test_focusing_and_awake_are_refused_during_maintenance(monkeypatch, matrix):
    _maintenance(monkeypatch, True)

    async def go():
        r1 = await orch_main.consciousness_focusing()
        r2 = await orch_main.consciousness_awake()
        await _settle()
        return r1, r2
    r1, r2 = asyncio.run(go())
    for r in (r1, r2):
        assert r.status_code == 409 and json.loads(r.body)["state"] == "suppressed"
    assert matrix.calls == []


def test_force_still_shifts_and_no_maintenance_shifts(monkeypatch, matrix):
    async def go():
        _maintenance(monkeypatch, True)
        forced = await orch_main.consciousness_focusing(force=True)
        _maintenance(monkeypatch, False)
        plain = await orch_main.consciousness_awake()
        await _settle()
        return forced, plain
    forced, plain = asyncio.run(go())
    assert forced["ok"] and plain["ok"]
    assert matrix.calls == ["focusing", "awake"]


def test_set_refuses_only_the_gpu_level(monkeypatch, matrix):
    _maintenance(monkeypatch, True)

    async def go():
        up = await orch_main.consciousness_set(
            orch_main.ConsciousnessRequest(tier="prime", level=3))
        down = await orch_main.consciousness_set(
            orch_main.ConsciousnessRequest(tier="prime", level=1))
        return up, down
    up, down = asyncio.run(go())
    assert up.status_code == 409
    assert down == {"ok": True} and matrix.calls == [("prime", ConsciousnessLevel.UNCONSCIOUS)]
