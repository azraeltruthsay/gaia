"""Key-shaped strings never go out in a Discord reply, voice gate on or off."""
import asyncio

from gaia_web.discord_interface import DiscordInterface


def test_reply_secret_scrubbed_with_voice_gate_off(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_GATE_ENABLED", "0")
    monkeypatch.setenv("OUTBOUND_PRIVACY_SECRETS_DIR", str(tmp_path))
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    iface = DiscordInterface.__new__(DiscordInterface)
    fake = "gsk_" + "Lm4" * 16
    out = asyncio.run(iface._apply_voice_gate(f"Sure:\n  key {fake}\n  done", "discord_dm_1"))
    assert fake not in out and "[redacted]" in out and out.endswith("\n  done")
    assert asyncio.run(iface._apply_voice_gate("Plain words.", "discord_dm_1")) == "Plain words."
