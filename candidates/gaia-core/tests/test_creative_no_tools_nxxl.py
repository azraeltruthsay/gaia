"""nxxl: a plain creative ask ("make a haiku") is written, not tooled. Her
selector isn't asked, the deliberation prompt carries no tool schema, and a
call to a tool that doesn't exist never runs or shows."""
import pathlib
from types import SimpleNamespace

import pytest

from gaia_core.cognition.agent_core import AgentCore
from gaia_core.cognition.nlu.intent_detection import needs_no_tool
from gaia_core.utils.prompt_builder import offers_tools

CREATIVE = [
    "Can you please make a haiku for me?",
    "Write a limerick about a forgetful robot.",
    "tell me a joke about penguins",
    "Could you compose a short poem about autumn rain?",
    "Write me a short story about a dragon who hates gold.",
    "Give me a riddle!",
    "Come up with two puns about coffee",
    "make up a song about Tuesday",
]

NOT_CREATIVE = [
    "What is a haiku?",
    "Can you explain haikus to me?",
    "Recite The Raven",
    "Read me the poem about the wheelbarrow",
    "Write a poem by Frost",            # an existing work
    "Write a poem and save it to a file",
    "Tell me a story about my campaign",
    "Search for a famous poem about the sea",
    "What were the lyrics to that song?",
    "Post a haiku in the channel",
    "Who won the most recent Formula 1 race?",
    "",
]


@pytest.mark.parametrize("text", CREATIVE)
def test_creative(text):
    assert needs_no_tool(text)


@pytest.mark.parametrize("text", NOT_CREATIVE)
def test_not_creative(text):
    assert not needs_no_tool(text)


def _self():
    return SimpleNamespace(config=SimpleNamespace(constants={"TOOL_ROUTING": {"ENABLED": True}}))


@pytest.mark.parametrize("text", CREATIVE)
def test_selector_not_asked_on_creative(monkeypatch, text):
    monkeypatch.setenv("TOOL_DECIDE_EVERY_TURN", "1")
    monkeypatch.setattr("gaia_core.cognition.agent_core._core_on_gpu", lambda: True)
    assert AgentCore._decide_every_turn(_self(), SimpleNamespace(intent="chat"), text) is False


def test_selector_still_asked_otherwise(monkeypatch):
    monkeypatch.setenv("TOOL_DECIDE_EVERY_TURN", "1")
    monkeypatch.setattr("gaia_core.cognition.agent_core._core_on_gpu", lambda: True)
    assert AgentCore._decide_every_turn(_self(), SimpleNamespace(intent="chat"),
                                        "Who won the most recent Formula 1 race?") is True


def _packet(text):
    return SimpleNamespace(content=SimpleNamespace(original_prompt=text, data_fields=[]),
                           tool_routing=None)


def test_no_tool_schema_for_creative():
    assert offers_tools("chat", _packet("Can you please make a haiku for me?")) is False
    assert offers_tools("chat", _packet("Recite The Raven")) is True
    assert offers_tools("chat") is True


def test_main_checks_every_call_before_running_it():
    # The stream's gate is call_problem on every call, with or without the
    # packet's list (Discord packets carry none), not only when a list exists.
    src = (pathlib.Path(__file__).resolve().parents[1] / "gaia_core" / "main.py").read_text()
    assert "_call_problem(pe.tool_name" in src
    assert "_tool_allowlist_active" not in src


def test_made_up_action_seeds_the_action_gap():
    from gaia_core.main import action_gap_seed
    seed = action_gap_seed("worldbuild", "poe", "Unknown action 'poe' for domain 'worldbuild'.",
                           "Can you please make a haiku for me?", "s1")
    assert seed and "wrong action on a real tool" in seed
