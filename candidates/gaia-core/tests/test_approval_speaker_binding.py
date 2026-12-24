"""Her background calls say so; an approval code goes to gaia-mcp with who
sent it, only Azrael's under enforce, and isn't kept in her history."""
from gaia_core.cognition import approval_reply as ar
from gaia_core.models import turn_context as tc
from gaia_core.utils import mcp_client


class Sessions:
    def __init__(self):
        self.meta = {}

    def get_session_meta(self, sid, key, default=None):
        return self.meta.get((sid, key), default)

    def set_session_meta(self, sid, key, value):
        self.meta[(sid, key)] = value


def test_a_call_with_no_turn_is_marked_as_her_background_work(monkeypatch):
    sent = {}
    monkeypatch.setattr(mcp_client, "_call_jsonrpc", lambda m, p, e, t: sent.update(p) or {"ok": True})
    monkeypatch.setattr(mcp_client, "_note_for_turn", lambda *a: None)
    monkeypatch.setattr(tc, "current_session", lambda: "")
    tc.clear_turn()
    mcp_client.call_jsonrpc("palace_lifecycle_sweep", {})
    assert sent["_speaker"]["background"] is True and sent["_speaker"]["operator"] is False


def test_an_approval_request_carries_who_asked(monkeypatch):
    seen = {}

    class R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"action_id": "a-1"}
    monkeypatch.setattr(mcp_client.requests, "post", lambda url, json, headers, timeout: seen.update(json) or R())
    monkeypatch.setattr(tc, "current_session", lambda: "")
    monkeypatch.setenv("MCP_LITE_ENDPOINT", "http://mcp.test:1/jsonrpc")
    assert mcp_client.request_approval_via_mcp("adapter_activate", {"slot": "s", "name": "n"})["ok"]
    assert seen["params"]["_speaker"]["background"] is True


def test_a_refused_approval_request_is_not_retried(monkeypatch):
    class R:
        status_code = 403
        text = ""

        def json(self):
            return {"ok": False, "authority": True, "error": "not for them"}
    monkeypatch.setattr(mcp_client.requests, "post", lambda *a, **k: R())
    monkeypatch.setenv("MCP_LITE_ENDPOINT", "http://mcp.test:1/jsonrpc")
    out = mcp_client.request_approval_via_mcp("run_shell", {"command": "ls", "_speaker": {"operator": False}})
    assert out == {"ok": False, "error": "not for them", "authority": True}


def _parked(sid):
    s = Sessions()
    ar.remember(s, sid, "a-1", "shell(run)")
    return s


def test_someone_elses_code_is_not_sent_under_enforce(monkeypatch):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    tc.set_speaker("discord_channel_5", {"operator": False, "id": "discord:2", "who": "Pat"})
    s = _parked("discord_channel_5")
    reply = ar.handle(s, "discord_channel_5", "482913", approve=lambda *a: 1 / 0)
    assert "Only Azrael" in reply


def test_the_operators_code_is_sent_with_his_speaker(monkeypatch):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    tc.set_speaker("discord_channel_6", {"operator": True, "id": "discord:1", "who": "Op"})
    seen = {}

    def fake(action_id, approval, speaker=None):
        seen.update(action_id=action_id, speaker=speaker)
        return {"ok": True, "result": {"ok": True, "result": {"stdout": "done"}}}
    monkeypatch.setattr(mcp_client, "approve_action_via_mcp", fake)
    s = _parked("discord_channel_6")
    assert ar.handle(s, "discord_channel_6", "482913").startswith("Approved")
    assert seen["speaker"]["operator"] is True


def test_someone_elses_code_is_sent_and_logged_in_log_mode(monkeypatch, caplog):
    monkeypatch.delenv("MCP_SPEAKER_MODE", raising=False)
    caplog.set_level("WARNING")
    tc.set_speaker("discord_channel_7", {"operator": False, "id": "discord:2", "who": "Pat"})
    s = _parked("discord_channel_7")
    sent = []
    ar.handle(s, "discord_channel_7", "482913", approve=lambda a, c: sent.append(c) or {"ok": False})
    assert sent == ["482913"] and "harden-log:" in caplog.text


def test_the_code_is_not_kept_in_history():
    assert ar.history_text("482913") == "[approval code]"
    assert ar.history_text("cancel") == "cancel"
