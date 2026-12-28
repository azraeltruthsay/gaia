"""idr0.1.1: her picture reached her only on the turn that answered the tool;
asked about it next, she didn't see it and invented details."""
import base64

import pytest

from gaia_core.utils import tool_images as ti

_PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


@pytest.fixture
def sketch(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_TOOL_IMAGE_ROOTS", str(tmp_path))
    ti._SEEN.clear()
    p = tmp_path / "20261228T000000_abcdef.png"
    p.write_bytes(_PNG)
    return str(p)


def _shown(sketch, sid="s1"):
    msgs = [{"role": "user", "content": "Draw me a heron"}]
    out = ti.attach_tool_images(msgs, {"ok": True, "image": sketch}, session_id=sid)
    assert isinstance(out[-1]["content"], list)


def test_the_next_message_about_it_gets_the_picture_again(sketch):
    _shown(sketch)
    assert ti.picture_for_followup("s1", "Is it how you wanted it to look?") == sketch


def test_a_prompt_built_twice_in_one_turn_is_still_that_turn(sketch):
    _shown(sketch)
    assert ti.picture_for_followup("s1", "Do you like it?") == sketch
    assert ti.picture_for_followup("s1", "Do you like it?") == sketch


def test_pointing_counts_only_on_the_next_turn_picture_words_later(sketch):
    _shown(sketch)
    ti.picture_for_followup("s1", "Thanks!")
    assert ti.picture_for_followup("s1", "What do you think of it?") is None
    assert ti.picture_for_followup("s1", "Would you change the colours in the drawing?") == sketch


def test_another_conversation_or_an_unrelated_message_gets_nothing(sketch):
    _shown(sketch)
    assert ti.picture_for_followup("s2", "Is it how you wanted it to look?") is None
    assert ti.picture_for_followup("s1", "What's the capital of France?") is None


def test_a_stale_or_missing_picture_is_not_shown(sketch, monkeypatch, tmp_path):
    _shown(sketch)
    loc, when, turns, last = ti._SEEN["s1"]
    ti._SEEN["s1"] = (loc, when - ti.SEEN_TTL_S - 1, turns, last)
    assert ti.picture_for_followup("s1", "the picture?") is None
    _shown(sketch)
    (tmp_path / "20261228T000000_abcdef.png").unlink()
    assert ti.picture_for_followup("s1", "the picture?") is None


def _built(text, sid):
    from gaia_common.protocols.cognition_packet import CognitionPacket, Content, Intent
    from gaia_core.utils import prompt_builder
    pkt = CognitionPacket(content=Content(original_prompt=text), intent=Intent(user_intent="chat"))
    pkt.header.session_id = sid
    return prompt_builder.build_from_packet(pkt)[-1]["content"]


def test_the_full_prompt_shows_it_again_labelled(sketch):
    _shown(sketch, sid="sess-9")
    content = _built("Is it how you wanted it to look?", "sess-9")
    assert isinstance(content, list)
    text = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
    assert ti.EARLIER_LABEL in text and "wanted it to look" in text
    assert any(p.get("type") == "image_url" for p in content)


def test_the_full_prompt_without_her_picture_is_plain_text(sketch):
    _shown(sketch, sid="sess-9")
    assert isinstance(_built("Is it how you wanted it to look?", "sess-10"), str)
