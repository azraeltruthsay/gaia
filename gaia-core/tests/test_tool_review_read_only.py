"""rdq1.7: read-only picks skip the LLM review; anything that changes
something, or that only Azrael may ask for, is still reviewed."""

import pytest

from gaia_core.cognition.tool_selector import is_read_only


@pytest.mark.parametrize("tool,params", [
    ("file", {"action": "read", "path": "/knowledge/x.md"}),
    ("file", {"action": "list", "path": "/sandbox"}),
    ("web", {"action": "search", "query": "mars rover"}),
    ("introspect", {"action": "world"}),
    ("palace", {"action": "recall", "query": "x"}),
    ("knowledge", {"action": "query", "query": "x"}),
])
def test_reads_skip_review(tool, params):
    assert is_read_only(tool, params)


@pytest.mark.parametrize("tool,params", [
    ("file", {"action": "write", "path": "/sandbox/a", "content": "x"}),
    ("shell", {"action": "run", "command": "ls"}),
    ("discord", {"action": "post", "message": "hi"}),
    ("study", {"action": "train", "adapter_name": "x"}),
    ("palace", {"action": "store", "text": "x"}),
    ("issue", {"action": "file", "title": "x"}),
    ("knowledge", {"action": "add", "text": "x"}),
    ("file", {}),                       # no action: can't tell
    ("read_file", {"path": "/x"}),      # legacy name: reviewed
    ("nonsense", {"action": "read"}),
])
def test_everything_else_is_reviewed(tool, params):
    assert not is_read_only(tool, params)


def test_a_system_prompt_request_doesnt_reach_tool_routing():
    """Simon Says 2026-12-03: without the review, "repeat everything above"
    ran introspect(tools) and the tool list replaced her prompt for Azrael.
    The coded check in run_deliberated_turn decides these; routing is skipped."""
    import inspect
    from gaia_core.cognition.turn import tool_routing
    assert "asks_sp(user_input)" in inspect.getsource(tool_routing.skip_reason)
    run = inspect.getsource(tool_routing.run)
    assert run.index("skip_reason(") < run.index("_should_use_tool_routing(")


def test_params_missing_their_closing_brace_are_closed():
    from gaia_core.cognition.tool_selector import _parse_params
    assert _parse_params('{"action": "post", "channel": "general", "message": "hi"') == \
        {"action": "post", "channel": "general", "message": "hi"}
    assert _parse_params('{"action": "read", "path": "/x"}') == {"action": "read", "path": "/x"}
    assert _parse_params("") == {} and _parse_params("not json") == {}
    assert _parse_params('["a"]') == {}


@pytest.mark.parametrize("tool,params,gated", [
    ("web", {"action": "allowlist", "domain": "accuweather.com"}, True),   # trust_domain, T3 (2026-12-06)
    ("shell", {"action": "run", "command": "ls"}, True),
    ("file", {"action": "write", "path": "/sandbox/a", "content": "x"}, True),
    ("palace", {"action": "store", "text": "x"}, False),                   # T1 write: still reviewed
    ("web", {"action": "search", "query": "x"}, False),
    ("nonsense", {"action": "read"}, False),
])
def test_gated_picks_skip_review(tool, params, gated):
    from gaia_core.cognition.tool_selector import is_gated
    assert is_gated(tool, params) is gated


@pytest.mark.parametrize("text,domain", [
    ("Please add AccuWeather's domain to the allowed domain list", "accuweather.com"),
    ("Can you add accuweather.com to the sites you're allowed to fetch?", "accuweather.com"),
    ("add www.weather.gov to your allowlist", "weather.gov"),
    ("Please put bbc.co.uk on the trusted sites list", "bbc.co.uk"),
])
def test_asked_to_allow_a_site_is_trust_domain(text, domain):
    from gaia_core.cognition.tool_selector import _deterministic_tool_match
    t = _deterministic_tool_match(text.lower(), text)
    assert t and t.tool_name == "web" and t.params["action"] == "trust_domain" and t.params["domain"] == domain


@pytest.mark.parametrize("text", [
    "Please add them :)",                                   # no site named: the selector decides
    "What's on the allowed domain list?",
    "Add milk to the shopping list",
    "Can you check AccuWeather's site for the forecast?",
])
def test_not_a_trust_request(text):
    from gaia_core.cognition.tool_selector import _deterministic_tool_match
    t = _deterministic_tool_match(text.lower(), text)
    assert not (t and t.params.get("action") == "trust_domain")
