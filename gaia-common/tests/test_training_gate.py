"""Automatic training is retired unless AUTO_TRAINING.enabled (2026-12-01)."""
from unittest.mock import patch

from gaia_common.utils.training_gate import auto_training_enabled


class _Cfg:
    def __init__(self, constants):
        self.constants = constants


def _with(constants):
    return patch("gaia_common.config.Config.get_instance", return_value=_Cfg(constants))


def test_off_when_unset():
    with _with({}):
        assert auto_training_enabled("x") is False


def test_off_in_shipped_constants():
    import json
    from pathlib import Path
    import gaia_common
    p = Path(gaia_common.__file__).parent / "constants" / "gaia_constants.json"
    assert json.loads(p.read_text())["AUTO_TRAINING"]["enabled"] is False


def test_on_when_enabled():
    with _with({"AUTO_TRAINING": {"enabled": True}}):
        assert auto_training_enabled("x") is True


def test_off_when_config_fails():
    with patch("gaia_common.config.Config.get_instance", side_effect=RuntimeError):
        assert auto_training_enabled("x") is False
