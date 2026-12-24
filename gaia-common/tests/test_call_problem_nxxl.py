"""nxxl: a call to a tool that doesn't exist (or a real tool's made-up
action) is found before anything runs, with or without the turn's list."""
import pytest

from gaia_common.utils.domain_tools import DOMAIN_TOOLS, call_problem, known_tool_names
from gaia_common.utils.tool_call_parser import ParseEventType, ToolCallParser


def _calls(model_output):
    parser = ToolCallParser()
    events = parser.feed(model_output) + parser.flush()
    return [e for e in events if e.type == ParseEventType.TOOL_CALL_DETECTED]


# Made-up outputs of the kind seen on "make me a haiku"-style asks.
INVENTED = [
    ('Sure!<tool_call>{"tool": "poetry", "action": "rhyme", "words": ["moon", "tune"]}</tool_call>', "unknown_tool"),
    ('<tool_call>{"tool": "poet", "action": "compose", "form": "limerick"}</tool_call>', "unknown_tool"),
    ('<tool_call>{"tool": "amusement", "action": "joke", "topic": "otters"}</tool_call>', "unknown_tool"),
    ('<tool_call>{"tool": "storyteller", "action": "tell", "about": "a lighthouse"}</tool_call>', "unknown_tool"),
    ('<tool_call>{"tool": "worldbuild", "action": "poe"}</tool_call>', "unknown_action"),
    ('<tool_call>{"tool": "web", "action": "write_sonnet"}</tool_call>', "unknown_action"),
]


@pytest.mark.parametrize("output,want", INVENTED)
@pytest.mark.parametrize("allowlist", [None, [], list(DOMAIN_TOOLS)])
def test_invented_calls_are_caught(output, want, allowlist):
    calls = _calls(output)
    assert len(calls) == 1
    c = calls[0]
    assert call_problem(c.tool_name, c.tool_action or "", allowlist) == want


@pytest.mark.parametrize("tool,action", [
    ("web", "search"), ("worldbuild", next(iter(DOMAIN_TOOLS["worldbuild"]["actions"]))),
    ("expand_context", "t3"), ("search", ""), ("remember", ""),
    ("fabric", "summarize"),        # dynamic: the pattern is the action
    ("web", ""),                    # no action: gaia-mcp says what's missing
])
def test_real_calls_pass(tool, action):
    assert call_problem(tool, action) is None
    assert call_problem(tool, action, list(DOMAIN_TOOLS)) is None


def test_near_miss_action_still_runs():
    # resolve_action's synonyms are real calls, not hallucinations
    assert call_problem("web", "mark_trusted") is None


def test_turn_allowlist_narrows():
    assert call_problem("shell", "run", ["web", "knowledge"]) == "unknown_tool"


def test_legacy_names_count_without_a_list():
    legacy = next(n for n in known_tool_names() if n not in {d.lower() for d in DOMAIN_TOOLS})
    assert call_problem(legacy, "") is None


def test_empty_name():
    assert call_problem("", "") == "unknown_tool"
