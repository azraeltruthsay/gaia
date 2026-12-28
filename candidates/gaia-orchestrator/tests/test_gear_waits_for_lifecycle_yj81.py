"""yj81.1: /consciousness/gear waits for the lifecycle. gaia-core routes by
the lifecycle; Core reached the GPU 9 s before it synced, and a turn sent
on "gear 1" went to Prime's CPU copy."""

from __future__ import annotations

import types

import pytest

from gaia_orchestrator import main as orch_main


@pytest.mark.parametrize("gear,lifecycle,want", [
    ("1", "focusing", "?"),     # Core on the GPU, lifecycle not synced yet
    ("1", "awake", "1"),
    ("1", "listening", "1"),
    ("2", "awake", "?"),
    ("2", "focusing", "2"),
    ("P", "sleep", "P"),        # sleep is Core on the CPU: not stuck transitioning
    ("P", "parked", "P"),
    ("0", "deep_sleep", "0"),
    ("P", "meditation", "P"),   # not checked
    ("1", None, "1"),           # no lifecycle: the matrix as before
])
def test_the_gear_agrees_with_the_lifecycle(gear, lifecycle, want):
    assert orch_main._gear_agreeing_with_lifecycle(gear, "x", lifecycle)[0] == want


@pytest.mark.asyncio
async def test_the_endpoint_reports_both(monkeypatch):
    matrix = {"core": {"actual": "conscious"}, "prime": {"actual": "subconscious"}}
    monkeypatch.setattr(orch_main, "_consciousness_matrix", types.SimpleNamespace(get_matrix=lambda: matrix))
    monkeypatch.setattr(orch_main, "_lifecycle_machine",
                        types.SimpleNamespace(_snapshot=types.SimpleNamespace(state="focusing")))
    out = await orch_main.consciousness_gear()
    assert out["gear"] == "?" and out["name"] == "TRANSITIONING"
    assert out["matrix_gear"] == "1" and out["lifecycle"] == "focusing"
    orch_main._lifecycle_machine._snapshot.state = "awake"
    assert (await orch_main.consciousness_gear())["gear"] == "1"
