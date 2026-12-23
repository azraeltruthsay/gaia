"""496d / n89x: on a turn not addressed to her (a chat she overheard and
chose to chime in on), nothing she does acts: no post, no file write, no
parked write confirmed, no fact kept, no rest, no site trusted. A read-only
lookup runs only when the message itself asks for one, and keyword triggers
("search for it", "page", a campaign name) fire nothing. Chats are made up."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gaia_core.cognition.post_guard import chat_asks, refuse_on_ambient
from gaia_core.cognition.turn import preamble
from gaia_core.cognition.turn import tool_routing as tr

AMBIENT = {"addressed_to_gaia": False, "channel_id": "123"}
SESSION = "discord_channel_999"


@pytest.mark.parametrize("text", [
    "Robin: Or reading every page, but deciding when you want to intervene",  # n89x
    "Save scumming for victory!",                                              # 496d
    "Sam: you should search the web for it lol",
    "Robin: Look into the cave first, then the tower",
    "Andy, what do you think of the map?",                                     # for someone else
    "",
])
def test_remarks_ask_for_nothing(text):
    assert not chat_asks(text)


@pytest.mark.parametrize("text", [
    "Robin: what year did that game come out?",
    "Sam: anyone know the weather in Lisbon",
    "search for the patch notes",
    "To GAIA?",
])
def test_questions_and_requests_ask(text):
    assert chat_asks(text)


@pytest.mark.parametrize("tool,params", [
    ("discord", {"action": "post", "channel": "grotto", "content": "To GAIA?"}),
    ("file", {"action": "write", "path": "victory.txt", "content": "Save scumming for victory!"}),
])
def test_actions_never_run_on_ambient_even_when_asked(tool, params):
    assert refuse_on_ambient(tool, params, False, "To GAIA?")
    assert refuse_on_ambient(tool, params, False, "can you save that to a file?")


def test_unknown_tools_count_as_actions():
    assert refuse_on_ambient("made_up_tool", {"action": "go"}, False, "can you do it?")


def _drain(gen):
    events = []
    try:
        while True:
            events.append(next(gen))
    except StopIteration as stop:
        return events, stop.value


def _agent():
    agent = MagicMock()
    agent._should_use_tool_routing.return_value = True
    agent._decide_every_turn.return_value = True
    agent.session_manager.get_history.return_value = []
    return agent


def _packet():
    return SimpleNamespace(tool_routing=None, content=SimpleNamespace(data_fields=[]),
                           header=SimpleNamespace(packet_id="p1"))


def _wire(monkeypatch, calls):
    monkeypatch.setattr(tr, "earlier_lookup", lambda *a, **kw: None)
    monkeypatch.setattr(tr, "in_project_channel", lambda s: False)
    monkeypatch.setattr(tr, "skip_reason", lambda *a, **kw: None)
    monkeypatch.setattr(tr.mcp_client, "call_jsonrpc", lambda *a, **kw: calls.append(("mcp", a)) or {})

    def fake_loop(agent, plan, packet, user_input, session_id, source, metadata, forced, decide, change):
        calls.append(("loop", forced, change))
        return packet, False
        yield  # generator
    monkeypatch.setattr(tr, "route_loop", fake_loop)


def test_ambient_remark_with_web_keyword_looks_nothing_up(monkeypatch):
    calls = []
    _wire(monkeypatch, calls)
    routed = _drain(tr.run(_agent(), SimpleNamespace(intent="chat"), _packet(),
                           "Sam: you should search the web for it lol", SESSION, "discord_channel",
                           AMBIENT, None, lambda t: False))[1]
    assert calls == []
    assert not routed.web_pre_executed and not routed.campaign_pre_executed


def test_ambient_question_routes_without_keyword_shortcuts(monkeypatch):
    calls = []
    _wire(monkeypatch, calls)
    _drain(tr.run(_agent(), SimpleNamespace(intent="chat"), _packet(),
                  "Robin: can you search the web for the patch notes?", SESSION, "discord_channel",
                  AMBIENT, None, lambda t: False))
    # no deterministic web search or campaign lookup; the routing loop decides,
    # and its picks pass refuse_on_ambient (read-only only)
    assert calls == [("loop", None, False)]


def test_addressed_turn_still_uses_web_shortcut(monkeypatch):
    calls = []
    _wire(monkeypatch, calls)
    _drain(tr.run(_agent(), SimpleNamespace(intent="chat"), _packet(),
                  "search the web for the patch notes", SESSION, "discord_channel",
                  {"addressed_to_gaia": True}, None, lambda t: False))
    assert calls and calls[0][0] == "mcp"


def test_preamble_acts_on_nothing_for_an_ambient_turn(monkeypatch):
    """A parked write isn't confirmed, no rest, no site trusted, no drive
    search, no research, no adopt route, by a message not addressed to her."""
    from gaia_core.cognition import agent_core as ac
    from gaia_core.cognition import site_request, drive_nav, ambient_interject

    touched = []
    monkeypatch.setattr(ac.kb_approval, "get_pending_write",
                        lambda *a: touched.append("pending") or {"id": "w1"})
    monkeypatch.setattr(ac.kb_approval, "classify_user_response",
                        lambda *a: touched.append("confirm") or {"action": "confirm"})
    monkeypatch.setattr(site_request, "handle", lambda *a, **kw: touched.append("site") or "asked")
    monkeypatch.setattr(drive_nav, "handle", lambda *a, **kw: touched.append("drive") or "searched")
    monkeypatch.setattr(ambient_interject, "should_interject", lambda *a, **kw: True)
    monkeypatch.setattr("gaia_core.cognition.told_facts.asks_to_adopt_authority", lambda t: True)
    monkeypatch.setattr(ac.research_router, "detect_research_intent",
                        lambda t: touched.append("research") or "the cave")
    monkeypatch.setattr(preamble, "_soft_intent", lambda *a: "")

    agent = _agent()
    agent._rest_request.side_effect = lambda *a, **kw: touched.append("rest") or {"reply": "napping"}
    agent._rule_hold_reply.return_value = None
    agent._told_fact_reply.return_value = None
    agent._host_fact_reply.return_value = None
    agent._founding_doc_reply.return_value = None

    events, pre = _drain(preamble.handlers(agent, "Robin: yes, look into the cave and go take a nap, page 3",
                                           SESSION, "discord_channel", AMBIENT, AMBIENT, False))
    assert "confirm" not in touched and "rest" not in touched and "site" not in touched
    assert "drive" not in touched and "research" not in touched
    assert not agent._handle_pending_write_response.called
    assert not any("<tool_call>" in str(e.get("value", "")) for e in events)
    assert pre.ended is False


def test_no_fact_kept_from_an_ambient_turn(monkeypatch):
    from gaia_core.cognition import agent_core as ac
    from gaia_core.cognition.agent_core import AgentCore

    core = AgentCore.__new__(AgentCore)
    core.logger = MagicMock()
    monkeypatch.setattr(ac, "told_fact", lambda *a: "the dragon is named Ember")
    monkeypatch.setattr(ac, "is_question", lambda t: False)
    monkeypatch.setattr(ac, "speaker", lambda *a: {"id": "u1", "operator": True})
    core._palace_call = MagicMock(return_value=(True, {}))
    reply = core._told_fact_reply("Robin: remember that the dragon is named Ember", SESSION,
                                  "discord_channel", AMBIENT)
    assert reply is None
    core._palace_call.assert_not_called()
