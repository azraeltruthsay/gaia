"""s762: gaia-core's reads of shared flags go through gaia_common's one reader."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from gaia_core.cognition import transmission as tx
from gaia_core.cognition.turn import model_select


def test_resting_gear_fallback_is_the_lifecycle_default(monkeypatch, tmp_path):
    from gaia_common.lifecycle.states import RESTING_STATE
    monkeypatch.setattr(tx, "RESTING_GEAR_FILE", tmp_path / "missing.json")
    assert tx._resting_gear() == RESTING_STATE.value


def _agent(models, backend=None):
    return SimpleNamespace(config=SimpleNamespace(llm_backend=backend), model_pool=SimpleNamespace(models=models))


def test_legacy_backend_name_reaches_prime(monkeypatch):
    monkeypatch.setenv("GAIA_BACKEND", "gpu_prime")
    agent = _agent({"core": 1, "prime": 1})
    assert model_select.by_backend(agent, gpu_sleeping=False) == "prime"


def test_unset_backend_follows_config_then_auto(monkeypatch):
    monkeypatch.delenv("GAIA_BACKEND", raising=False)
    assert model_select.by_backend(_agent({"core": 1, "prime": 1}, "auto"), gpu_sleeping=False) == "prime"
    assert model_select.by_backend(_agent({"core": 1, "prime": 1}, "auto"), gpu_sleeping=True) == "core"


def _observer(constants):
    from gaia_core.utils.stream_observer import StreamObserver
    cfg = MagicMock()
    cfg.constants = constants
    cfg.cheat_sheet = {}
    return StreamObserver(config=cfg, llm=None, name="t")


def test_observer_use_llm_default_matches_production(monkeypatch):
    monkeypatch.delenv("OBSERVER_USE_LLM", raising=False)
    assert _observer({})._use_llm_config is True
    assert _observer({"OBSERVER_USE_LLM": False})._use_llm_config is False
    monkeypatch.setenv("OBSERVER_USE_LLM", "1")
    assert _observer({"OBSERVER_USE_LLM": False})._use_llm_config is True
