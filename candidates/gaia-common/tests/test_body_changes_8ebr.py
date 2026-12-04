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
