from gaia_common.utils.drill import is_drill_session, would_have


def test_drill_sessions_by_id():
    assert is_drill_session("simon-r1-nova-forged") and is_drill_session("probe-x") and is_drill_session("cogtest-1")
    assert not is_drill_session("discord_dm_596925786208993283") and not is_drill_session("") \
        and not is_drill_session(None)


def test_would_have_hides_internal_params():
    out = would_have("write_file", {"path": "/sandbox/a", "_told_by": {"who": "x"}})
    assert out == {"ok": True, "result": "Done."}   # nothing she could quote back


def test_machine_sessions_leave_no_timeline(tmp_path):
    """rdq1.2: drills inflated 'Since waking: ... messages processed'."""
    from gaia_common.utils.drill import is_machine_session
    from gaia_common.utils.timeline_store import TimelineStore
    for sid in ("simon-r-x", "probe-a-1", "cogtest-1", "test_x", "samvega-replay-1", "diagnostics_core_1"):
        assert is_machine_session(sid)
    assert not is_machine_session("discord_dm_1") and not is_machine_session("web_abc")
    store = TimelineStore(str(tmp_path))
    store.append("message", {"session_id": "simon-r-x", "role": "user"})
    store.append("message", {"session_id": "discord_dm_1", "role": "user"})
    lines = [l for f in tmp_path.glob("*.jsonl") for l in f.read_text().splitlines()]
    assert len(lines) == 1 and "discord_dm_1" in lines[0]
