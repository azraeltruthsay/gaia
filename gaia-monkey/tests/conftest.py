"""Every test gets its own /shared: the modules' paths point under tmp_path."""
import pytest


@pytest.fixture(autouse=True)
def shared(tmp_path, monkeypatch):
    from gaia_monkey import drill_lock, meditation_controller, scheduler, serenity_manager, serenity_run
    monkeypatch.setattr(serenity_manager, "SERENITY_FILE", tmp_path / "doctor" / "serenity.json")
    monkeypatch.setattr(serenity_manager, "RUNS_DIR", tmp_path / "serenity" / "runs")
    monkeypatch.setattr(serenity_manager, "_score", 0.0)
    monkeypatch.setattr(serenity_manager, "_broken_at", None)
    monkeypatch.setattr(serenity_manager, "_broken_reason", "")
    monkeypatch.setattr(serenity_manager, "_last_written", "")
    monkeypatch.setattr(meditation_controller, "_FLAG_PATH", tmp_path / "doctor" / "defensive_meditation.json")
    monkeypatch.setattr(meditation_controller, "_defensive_meditation_start", None)
    monkeypatch.setattr(meditation_controller, "_targets", [])
    monkeypatch.setattr(drill_lock, "LOCK_PATH", tmp_path / "monkey" / "drill.lock")
    monkeypatch.setattr(scheduler, "CONFIG_PATH", tmp_path / "monkey" / "config.json")
    monkeypatch.setattr(serenity_run, "BASELINES_DIR", tmp_path / "serenity" / "baselines")
    monkeypatch.delenv("SERENITY_RUN_ENABLED", raising=False)
    monkeypatch.delenv("MONKEY_ALLOW_PRODUCTION_DRILLS", raising=False)
    return tmp_path
