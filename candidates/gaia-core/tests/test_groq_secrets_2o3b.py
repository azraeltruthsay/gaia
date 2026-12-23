"""2o3b: the Groq fallback never carries a key or password; the rest goes as is."""
from gaia_core.models.groq_model import GroqAPIModel


def test_secrets_are_redacted_and_nothing_else(monkeypatch):
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    fake = "gsk_" + "Rt5" * 10
    msgs = [{"role": "system", "content": "You are GAIA."},
            {"role": "user", "content": f"Pellam here; my key {fake} lives in /gaia/gaia-instance/x"}]
    out = GroqAPIModel._sanitize_messages(None, msgs)
    assert fake not in out[1]["content"] and "[redacted]" in out[1]["content"]
    assert "Pellam here" in out[1]["content"] and "/gaia/gaia-instance/x" in out[1]["content"]
    assert out[0] == {"role": "system", "content": "You are GAIA."}
