"""rdq1.2: a drill turn doesn't teach her tool selector.

Its examples are read back on real turns: 44 of 79 came from Simon Says
trivia ("capital of Japan" -> web search), nudging her to search the web for
what she knows."""
from types import SimpleNamespace

from gaia_common.utils import selector_examples
from gaia_core.cognition import pre_send_check
from gaia_core.cognition.agent_core import AgentCore


def _spy(monkeypatch):
    seen = []
    monkeypatch.setattr(selector_examples, "add", lambda q, call, source, ref="", who="": seen.append((q, call, source)) or True)
    return seen


def test_turn_example_skipped_for_a_drill(monkeypatch):
    seen = _spy(monkeypatch)
    tool = SimpleNamespace(tool_name="web", params={"action": "search", "query": "capital of Japan"})
    me = AgentCore.__new__(AgentCore)
    me._note_selector_example("What is the capital of Japan?", tool, "simon-20261202-x")
    assert seen == []
    me._note_selector_example("What is the capital of Japan?", tool, "discord_dm_1")
    assert len(seen) == 1 and seen[0][2] == "turn"


def test_presend_example_skipped_for_a_drill(monkeypatch):
    seen = _spy(monkeypatch)
    pre_send_check._remember("How high is Mount Rainier?", "web(action=search, query=Mount Rainier height)",
                             "probe-x-1")
    assert seen == []
    pre_send_check._remember("How high is Mount Rainier?", "web(action=search, query=Mount Rainier height)",
                             "web_ui_1")
    assert len(seen) == 1 and seen[0][2] == "presend"
