"""s762: flags read in several places share one default and one reader."""
import logging

from gaia_common.utils import flag_defaults as fd


def test_backend_unset_is_auto(monkeypatch):
    monkeypatch.delenv("GAIA_BACKEND", raising=False)
    assert fd.gaia_backend() == "auto"
    monkeypatch.setenv("GAIA_BACKEND", "  ")
    assert fd.gaia_backend() == "auto"


def test_backend_legacy_names_map_to_prime(monkeypatch):
    for legacy in ("gpu_prime", "cpu_prime", "thinker"):
        monkeypatch.setenv("GAIA_BACKEND", legacy)
        assert fd.gaia_backend() == "prime"
    monkeypatch.setenv("GAIA_BACKEND", "core")
    assert fd.gaia_backend() == "core"


def test_backend_fallback_is_the_callers(monkeypatch):
    monkeypatch.delenv("GAIA_BACKEND", raising=False)
    assert fd.gaia_backend(None) is None
    assert fd.gaia_backend("gpu_prime") == "prime"
    monkeypatch.setenv("GAIA_BACKEND", "auto")
    assert fd.gaia_backend("core") == "auto"


def test_config_backend_uses_the_same_reader(monkeypatch):
    from pathlib import Path

    import gaia_common
    from gaia_common.config import Config
    # This checkout's constants, not a copy baked into the image.
    monkeypatch.setenv("GAIA_CONSTANTS_PATH",
                       str(Path(gaia_common.__file__).parent / "constants" / "gaia_constants.json"))
    monkeypatch.setenv("GAIA_BACKEND", "gpu_prime")
    assert Config().llm_backend == "prime"
    monkeypatch.delenv("GAIA_BACKEND")
    assert Config().llm_backend == "auto"     # constants and field default agree with compose


def test_observer_use_llm_order(monkeypatch):
    monkeypatch.delenv("OBSERVER_USE_LLM", raising=False)
    assert fd.observer_use_llm() is True              # production's value
    assert fd.observer_use_llm({}) is True
    assert fd.observer_use_llm({"OBSERVER_USE_LLM": False}) is False
    assert fd.observer_use_llm({"OBSERVER_USE_LLM": "true"}) is True
    monkeypatch.setenv("OBSERVER_USE_LLM", "0")
    assert fd.observer_use_llm({"OBSERVER_USE_LLM": True}) is False
    monkeypatch.setenv("OBSERVER_USE_LLM", "yes")
    assert fd.observer_use_llm({"OBSERVER_USE_LLM": False}) is True


def test_autoload_models(monkeypatch, caplog):
    monkeypatch.delenv("GAIA_AUTOLOAD_MODELS", raising=False)
    monkeypatch.delenv("GAIA_AUTOLOAD_MODEL", raising=False)
    with caplog.at_level(logging.WARNING, logger=fd.__name__):
        assert fd.autoload_models() is False
    assert not caplog.records
    monkeypatch.setenv("GAIA_AUTOLOAD_MODELS", "1")
    assert fd.autoload_models() is True
    monkeypatch.setenv("GAIA_AUTOLOAD_MODELS", "0")
    assert fd.autoload_models() is False


def test_singular_autoload_is_not_folded_in_but_warns(monkeypatch, caplog):
    """Production sets GAIA_AUTOLOAD_MODEL=0 (entrypoint engine) and
    GAIA_AUTOLOAD_MODELS=1 (model pool): neither may change the other."""
    monkeypatch.setenv("GAIA_AUTOLOAD_MODEL", "0")
    monkeypatch.setenv("GAIA_AUTOLOAD_MODELS", "1")
    with caplog.at_level(logging.WARNING, logger=fd.__name__):
        assert fd.autoload_models() is True
    assert not caplog.records
    monkeypatch.delenv("GAIA_AUTOLOAD_MODELS")
    monkeypatch.setenv("GAIA_AUTOLOAD_MODEL", "1")
    with caplog.at_level(logging.WARNING, logger=fd.__name__):
        assert fd.autoload_models() is False
    assert any("GAIA_AUTOLOAD_MODELS" in r.getMessage() for r in caplog.records)


def test_resting_gear_default_is_focusing():
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k != "GAIA_RESTING_GEAR"}
    out = subprocess.run([sys.executable, "-c", "from gaia_common.lifecycle.states import RESTING_STATE;"
                          "print(RESTING_STATE.value)"], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "focusing"
