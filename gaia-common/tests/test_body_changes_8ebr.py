"""8ebr.2: what changed in her in the last hour, from the system itself."""
from gaia_common.utils.body_changes import changes_line

NOW = 1_800_000_000.0


def test_restart_shift_and_standby_are_named():
    line = changes_line(
        now=NOW,
        process_start=lambda: NOW - 120,
        last_shift=lambda: {"at": NOW - 60, "gpu": "prime"},
        lifecycle_events=lambda since: [{"ts": NOW - 900, "summary": "awake → parked (standby_idle, 20s)"},
                                        {"ts": NOW - 800, "summary": "parked → awake (gpu_wake, 7s)"}])
    assert line.startswith("Changes (last hour): I was restarted at")
    assert "my minds changed places" in line and "Prime is on the GPU now" in line
    assert "went to standby and woke once" in line


def test_nothing_changed_is_said_only_when_every_source_was_read():
    quiet = dict(now=NOW, process_start=lambda: NOW - 86400,
                 last_shift=lambda: {"at": NOW - 7200, "gpu": "core"}, lifecycle_events=lambda since: [])
    assert "none" in changes_line(**quiet)
    assert changes_line(**{**quiet, "last_shift": lambda: None}) == ""


def test_old_changes_are_not_news():
    line = changes_line(now=NOW, process_start=lambda: NOW - 4000,
                        last_shift=lambda: {"at": NOW - 5000, "gpu": "core"}, lifecycle_events=lambda since: [])
    assert "restarted" not in line and "changed places" not in line


def test_world_state_keeps_her_body_over_the_cap():
    from gaia_common.utils.world_state import format_world_state_snapshot
    full = format_world_state_snapshot(max_lines=40).splitlines()
    capped = format_world_state_snapshot(max_lines=8)
    if any(ln.startswith("Minds:") for ln in full) and "Recent Events:" in full:
        assert "Recent Events:" not in capped


def test_doctor_concerns_reach_wellness(tmp_path, monkeypatch):
    import json
    from gaia_common.utils import world_state
    d = tmp_path / "doctor"
    d.mkdir()
    (d / "status.json").write_text(json.dumps({"active_alarms": ["inventory"]}))
    (d / "alarms.json").write_text(json.dumps([{"service": "inventory", "reason":
        "the generated service inventory no longer matches the code: run scripts/x.py"}]))
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    assert world_state.doctor_concerns() == ["the generated service inventory no longer matches the code"]
    snap = world_state.format_world_state_snapshot(max_lines=40)
    assert "Wellness: my doctor has a concern open — the generated service inventory" in snap
    assert world_state.world_state_detail()["doctor_concerns"]
    (d / "status.json").write_text(json.dumps({"active_alarms": []}))
    assert "my doctor" not in world_state.format_world_state_snapshot(max_lines=40)


def test_place_names_spell_out_the_state():
    from gaia_common.utils.locality import place_names
    assert place_names("Richland, WA") == "Richland, WA (Richland, Washington)"
    assert place_names("Paris") == "Paris"
    assert place_names("") == ""


def test_world_detail_says_the_time_in_words():
    """A bare epoch was read as 2025-03-29T14:23:31Z (2026-12-05)."""
    import time as _t
    from gaia_common.utils.world_state import world_state_detail
    d = world_state_detail()
    assert d["clock_utc"] == _t.strftime("%Y-%m-%d %H:%M:%S UTC", _t.gmtime(d["ts"]))
    assert any(k.startswith("user_local_time") for k in d)


def test_world_detail_says_how_the_minds_were_made(monkeypatch):
    from gaia_common.utils import self_model, world_state
    monkeypatch.setattr(self_model, "minds", lambda: {"Core": {"weights": "X-GAIA-Core-v2-Q6_K.gguf"}, "Prime": {"weights": "?"}})
    monkeypatch.setattr(self_model, "lineage_of", lambda w: {"history": "made in November"} if w.startswith("X") else {})
    assert world_state._minds_made() == {"Core": "made in November"}
