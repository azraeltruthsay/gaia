from gaia_common.utils.drill import is_drill_session, would_have


def test_drill_sessions_by_id():
    assert is_drill_session("simon-r1-nova-forged") and is_drill_session("probe-x") and is_drill_session("cogtest-1")
    assert not is_drill_session("discord_dm_596925786208993283") and not is_drill_session("") \
        and not is_drill_session(None)


def test_would_have_hides_internal_params():
    out = would_have("write_file", {"path": "/sandbox/a", "_told_by": {"who": "x"}})
    assert out["_drill"]["done"] is False and "_told_by" not in out["_drill"]["params"]
    assert "drill" not in out["result"].lower()
