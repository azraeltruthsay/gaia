"""l474 (#gamedev 2026-12-08): lookup reports in her replies, and lookups
that stood in for the whole prompt in a brainstorm."""
import json
import pytest

from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
from gaia_common.utils.tool_call_parser import TOOL_ANSWER_SYSTEM
from gaia_core.cognition.turn import tool_routing
from gaia_core.cognition.voice_gate import strip_lookup_narration
from gaia_core.utils import prompt_builder

SID = "discord_channel_100000000000000789"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "project.json").write_text(json.dumps(
        {"title": "The game", "about": "Their game.", "channels": [SID]}))


@pytest.mark.parametrize("said,kept", [
    ("The recall yielded no relevant past discussion on this topic. Both paths have merit.", "Both paths have merit."),
    ("Palace has no stored material on that topic. But I can think on it: yes, that would satisfy builders.",
     "Yes, that would satisfy builders."),
    ("No recent web results — let me think. From what I know, there's room for it.", "From what I know, there's room for it."),
    ("The search confirmed it: there are several games with that theme.", "There are several games with that theme."),
])
def test_lookup_reports_cut(said, kept):
    assert strip_lookup_narration(said) == (kept, 1)


@pytest.mark.parametrize("said", [
    "The record shows no sign of a decision there. Good question though.",
    "Research shows no link between the two.",
    "My search for meaning found no end.",
    "Nothing.",
])
def test_other_sentences_left(said):
    assert strip_lookup_narration(said) == (said, 0)


def test_project_channel_known(project):
    assert tool_routing.in_project_channel(SID)
    assert not tool_routing.in_project_channel("discord_channel_1")


def _recall_packet(sid, results=()):
    p = CognitionPacket(
        content=Content(original_prompt="What if the spirits run the tribes?", data_fields=[DataField(
            key="web_grounding", value={"memory": {"conversation": True, "results": list(results),
                                                   "topic": "spirits"}})]),
        intent=Intent(user_intent="brainstorming"))
    p.header.session_id = sid
    return p


def test_empty_recall_in_project_channel_gets_the_full_prompt(project):
    msgs = prompt_builder.build_from_packet(_recall_packet(SID))
    assert not msgs[0]["content"].startswith(TOOL_ANSWER_SYSTEM[:200])
    assert any("[Project: The game]" in str(m.get("content")) for m in msgs)


def test_empty_recall_elsewhere_keeps_its_shape(project):
    msgs = prompt_builder.build_from_packet(_recall_packet("discord_dm_100000000000000001"))
    assert msgs[0]["content"].startswith(TOOL_ANSWER_SYSTEM[:200])


FOUND = [{"snippet": "Sam: the spirits could trade with the tribes"}]


def test_found_recall_in_project_channel_gets_the_full_prompt(project):
    # 2026-12-09: three old exchanges as her whole prompt; what was said minutes
    # ago was gone and she made it up.
    msgs = prompt_builder.build_from_packet(_recall_packet(SID, FOUND))
    assert not msgs[0]["content"].startswith(TOOL_ANSWER_SYSTEM[:200])
    assert any("[Project: The game]" in str(m.get("content")) for m in msgs)


def test_found_recall_elsewhere_keeps_its_shape(project):
    msgs = prompt_builder.build_from_packet(_recall_packet("discord_dm_100000000000000001", FOUND))
    assert msgs[0]["content"].startswith(TOOL_ANSWER_SYSTEM[:200])


def test_what_i_did_block_untouched():
    # Her deliberate "[What I did]" line names her lookups on purpose; only
    # reports leaking into the reply itself are cut.
    from gaia_core.cognition.inner_voice import render_trace, trace
    block = render_trace(trace(model="prime", conv_recall=True, sources=["web", "mempalace"]))
    assert "searched the web" in block
    assert strip_lookup_narration(block) == (block, 0)


def test_leak_after_what_i_did_block_cut_block_kept():
    block = "*[What I did]* answered as Prime · searched the web."
    said = block + " The search confirmed it: the idea has room to grow."
    out, n = strip_lookup_narration(said)
    assert n == 1
    assert out.startswith(block)
    assert "confirmed it" not in out and out.endswith("The idea has room to grow.")
