"""gaia-nano was retired; orchestrator state saved before rdq1 still lists it."""
from gaia_orchestrator.models.schemas import GPUWatchState, OrchestratorState


def test_saved_watch_state_drops_nano():
    ws = GPUWatchState.model_validate({"tiers": {"nano": {"name": "nano", "role": "nano"},
                                                 "core": {"name": "core", "role": "core"}}})
    assert "nano" not in ws.tiers and "core" in ws.tiers


def test_saved_orchestrator_state_with_nano_key_loads():
    st = OrchestratorState.model_validate({"nano": {"mode": "gpu", "transitions": 3}})
    assert not hasattr(st, "nano") or "nano" not in st.model_dump()
