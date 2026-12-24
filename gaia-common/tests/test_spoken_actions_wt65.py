"""wt65: the tool catalog names what code does when asked in words, so a
request no tool serves isn't written as an invented action (manage(gear_shift))."""
from gaia_common.utils import domain_tools as dt


def test_gear_request_is_listed_only_when_its_flag_is_on(monkeypatch):
    monkeypatch.delenv("GEAR_REQUEST_ENABLED", raising=False)
    assert dt.spoken_actions_line() == ""          # flag off: the prompt is as it was
    assert "Done by code" not in dt.build_prompt_catalog()
    monkeypatch.setenv("GEAR_REQUEST_ENABLED", "1")
    on = dt.spoken_actions_line()
    assert "changing gears now" in on and "Azrael" in on and "deep focus" in on and "!gear1" in on
    assert on in dt.build_prompt_catalog()


def test_the_gear_request_has_an_operator_tier():
    assert dt.BEHAVIOR_AUTHORITY["request_gear_shift"]["authority"] == "T2"
    assert dt.tier_map()["behavior.request_gear_shift"] == "T2"
    # no tool action was invented for it
    assert "gear_shift" not in dt.DOMAIN_ACTIONS.get("manage", [])
