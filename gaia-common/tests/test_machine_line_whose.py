"""2027-01-02: the Machine line says whose machine it is. In a channel, "a
workstation with an RTX 5080" was read as the person's hardware."""
from gaia_common.utils import world_state as ws


def test_machine_line_is_her_own_workstation(monkeypatch):
    monkeypatch.setattr(ws, "_machine", lambda: "a GPU with 16 GB; 32 threads; 47.0 GB RAM (read from the hardware)")
    line = [x for x in ws.format_world_state_snapshot(max_lines=60).splitlines() if x.startswith("Machine:")]
    assert line == ["Machine: the workstation I run on has a GPU with 16 GB; 32 threads; 47.0 GB RAM (read from the hardware)"]


def test_unreadable_machine_is_left_out(monkeypatch):
    monkeypatch.setattr(ws, "_machine", lambda: "unknown (could not be read)")
    assert not any(x.startswith("Machine:") for x in ws.format_world_state_snapshot(max_lines=60).splitlines())
