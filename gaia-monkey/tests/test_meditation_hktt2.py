"""hktt.2: meditation names its drilled containers and ends with the drill."""
import json

from gaia_monkey import chaos_engine, main, meditation_controller as mc


def _flag(shared):
    return json.loads((shared / "doctor" / "defensive_meditation.json").read_text())


def test_flag_names_the_targets(shared):
    mc.enter(["gaia-core-candidate"])
    f = _flag(shared)
    assert f["active"] and f["targets"] == ["gaia-core-candidate"] and f["max_duration"] and f["started"]
    mc.exit_meditation()
    assert _flag(shared) == {"active": False} and not mc.is_active()


def test_a_container_drill_exits_meditation_when_it_ends(shared, monkeypatch):
    seen = {}

    def drill(targets):
        seen["during"] = _flag(shared)
        return {"drill_results": []}

    monkeypatch.setattr(chaos_engine, "run_container_drill", drill)
    main._container_drill_in_meditation(["gaia-core-candidate", "gaia-core"])
    assert seen["during"]["active"] and seen["during"]["targets"] == ["gaia-core-candidate"]   # prod not relaxed
    assert not mc.is_active() and _flag(shared)["active"] is False


def test_it_exits_even_when_the_drill_raises(shared, monkeypatch):
    def drill(targets):
        raise RuntimeError("docker went away")
    monkeypatch.setattr(chaos_engine, "run_container_drill", drill)
    try:
        main._container_drill_in_meditation(["gaia-mcp-candidate"])
    except RuntimeError:
        pass
    assert not mc.is_active()


def test_an_operator_meditation_is_left_alone(shared, monkeypatch):
    mc.enter(["gaia-mcp-candidate"])
    monkeypatch.setattr(chaos_engine, "run_container_drill", lambda t: {})
    main._container_drill_in_meditation(["gaia-mcp-candidate"])
    assert mc.is_active()     # the drill didn't enter it, so it doesn't end it
