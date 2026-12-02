"""gaia-nano was retired; snapshots saved before rdq1 still list it."""
from gaia_common.lifecycle.snapshot import LifecycleSnapshot
from gaia_common.lifecycle.states import TIER_EXPECTATIONS


def test_old_snapshot_with_nano_loads_without_it():
    snap = LifecycleSnapshot.model_validate(
        {"tiers": {"core": {}, "nano": {"vram_mb": 900}, "prime": {}}})
    assert "nano" not in snap.tiers and set(snap.tiers) == {"core", "prime"}


def test_default_snapshot_has_no_nano():
    assert "nano" not in LifecycleSnapshot().tiers


def test_no_gear_expects_nano():
    assert all("nano" not in tiers for tiers in TIER_EXPECTATIONS.values())

