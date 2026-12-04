"""8ebr: a probe's deliberation prompts are captured when its prefix is
listed; a real person's never are."""
import json

from gaia_core.cognition import deliberation as d
from gaia_core.models import turn_context as tc


def _captured(tmp_path):
    return [json.loads(line) for f in (tmp_path / "deliberation_capture").glob("*.jsonl")
            for line in f.read_text().splitlines()]


def test_listed_probe_is_captured_with_its_session(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("DELIBERATION_CAPTURE_DIR", raising=False)
    (tmp_path / "deliberation_capture").mkdir()
    (tmp_path / "deliberation_capture" / "sessions").write_text("probe-body-\n")
    tc.set_turn("probe-body-1-g1-gpu", "t1")
    try:
        d._capture_prompt([{"role": "user", "content": "hi"}], "core", None, False)
    finally:
        tc.clear_turn()
    rows = _captured(tmp_path)
    assert len(rows) == 1 and rows[0]["session"] == "probe-body-1-g1-gpu"


def test_a_real_session_is_never_captured(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("DELIBERATION_CAPTURE_DIR", raising=False)
    (tmp_path / "deliberation_capture").mkdir()
    (tmp_path / "deliberation_capture" / "sessions").write_text("discord_dm_\nweb_\n")
    for sid in ("discord_dm_596925786208993283", "web_9868c2b7"):
        tc.set_turn(sid, "t1")
        try:
            d._capture_prompt([{"role": "user", "content": "private"}], "core", None, False)
        finally:
            tc.clear_turn()
    assert _captured(tmp_path) == []


def test_no_flag_file_no_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("DELIBERATION_CAPTURE_DIR", raising=False)
    tc.set_turn("probe-body-1", "t1")
    try:
        d._capture_prompt([{"role": "user", "content": "x"}], "core", None, False)
    finally:
        tc.clear_turn()
    assert not (tmp_path / "deliberation_capture").exists()


def test_the_callers_session_is_enough(tmp_path, monkeypatch):
    """Deliberation runs where no turn is set; it passes its session_id."""
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("DELIBERATION_CAPTURE_DIR", raising=False)
    (tmp_path / "deliberation_capture").mkdir()
    (tmp_path / "deliberation_capture" / "sessions").write_text("probe-body-\n")
    d._capture_prompt([{"role": "user", "content": "hi"}], "core", None, False, session_id="probe-body-2-g1")
    assert [r["session"] for r in _captured(tmp_path)] == ["probe-body-2-g1"]
