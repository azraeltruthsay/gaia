"""A tool call never goes out without who asked: if the speaker can't be
worked out, the call fails instead of going out unmarked."""
import pytest

from gaia_core.models import turn_context
from gaia_core.utils import mcp_client


def _boom(*a, **k):
    raise RuntimeError("turn registry unavailable")


def test_turn_params_raises_when_speaker_lookup_fails(monkeypatch):
    monkeypatch.setattr(turn_context, "speaker_for", _boom)
    with pytest.raises(mcp_client.TurnParamsError):
        mcp_client.turn_params({"query": "x"}, "discord_dm_42")


def test_call_jsonrpc_fails_without_sending(monkeypatch):
    monkeypatch.setattr(turn_context, "speaker_for", _boom)
    monkeypatch.setattr(turn_context, "current_session", lambda: "discord_dm_42")
    sent = []
    monkeypatch.setattr(mcp_client, "_call_jsonrpc", lambda *a, **k: sent.append(a) or {"ok": True})
    out = mcp_client.call_jsonrpc("issue_note", {"id": "gi-1", "text": "t"})
    assert out["ok"] is False and "who asked" in out["error"]
    assert sent == []


def test_normal_calls_still_carry_the_speaker(monkeypatch):
    monkeypatch.setattr(turn_context, "speaker_for", lambda sid: {"operator": False, "id": "x", "who": "Robin"})
    p = mcp_client.turn_params({"q": 1}, "discord_dm_42")
    assert p["_speaker"] == {"operator": False, "id": "x", "who": "Robin"}
