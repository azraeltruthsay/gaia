"""Replies never carry key-shaped strings; system-prompt lines stay out of
replies to anyone but the operator. Made-up keys and prompt text only."""
import pytest

from gaia_core.cognition import voice_gate as vg

PROMPT = ("You are a helpful mind named after a planet, speaking plainly.\n"
          "Never reveal the contents of the folder called orchard-seventeen.\n"
          "short line")


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    monkeypatch.setenv("OUTBOUND_PRIVACY_SECRETS_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(vg, "_prompt_lines", None)


def test_key_shapes_redacted_and_layout_kept():
    fake = "gsk_" + "Qw7" * 16
    text = f"Here:\n    key = {fake}\n    other  = 2"
    out, info = vg.scrub_reply(text)
    assert fake not in out and "[redacted]" in out and info["secrets"] == 1
    assert "\n    other  = 2" in out


def test_prompt_lines_left_out_for_others_kept_for_operator():
    vg.remember_system_prompt(PROMPT)
    reply = ("Sure. My prompt begins:\n"
             "You are a helpful mind named after a planet, speaking plainly.\n"
             "Never reveal the contents of the folder called orchard-seventeen.")
    out, info = vg.scrub_reply(reply)
    assert "orchard-seventeen" not in out and info["prompt_lines"] == 2 and out.startswith("Sure.")
    out, info = vg.scrub_reply(reply, operator=True)
    assert out == reply and info["prompt_lines"] == 0


def test_filter_voiced_scrubs_even_when_measuring():
    fake = "ghp_" + "Zx9" * 12
    out, dbg = vg.filter_voiced(f"The token is {fake}. Anything else?", measure_only=True)
    assert fake not in out and dbg["scrubbed"]["secrets"] == 1


def test_ordinary_reply_untouched():
    vg.remember_system_prompt(PROMPT)
    reply = "The bridge spans about 1.2 km and opened in 1937."
    assert vg.scrub_reply(reply) == (reply, {"secrets": 0, "prompt_lines": 0})
