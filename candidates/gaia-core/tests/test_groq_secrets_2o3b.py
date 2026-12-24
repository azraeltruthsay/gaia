"""2o3b: the Groq fallback never carries a key, a registry name, a campaign
entry name or a local path; names become placeholders so the turn still reads.
Made-up names only."""
import pytest

from gaia_core.models.groq_model import GroqAPIModel


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from gaia_common.utils import outbound_privacy as op
    from gaia_common.utils.people import PeopleRegistry
    reg = PeopleRegistry(tmp_path / "people")
    p = reg.create("Pellam")
    reg.set_name(p["id"], "first", "Pellam")
    reg.set_name(p["id"], "last", "Orrick")
    monkeypatch.setenv("OUTBOUND_PRIVACY_PEOPLE_DIR", str(tmp_path / "people"))
    monkeypatch.setenv("OUTBOUND_PRIVACY_SECRETS_DIR", str(tmp_path / "no-secrets"))
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    op.reset_caches()
    yield
    op.reset_caches()


def test_secrets_names_and_paths_are_redacted(registry):
    fake = "gsk_" + "Rt5" * 10
    msgs = [{"role": "system", "content": "You are GAIA."},
            {"role": "user", "content": f"Pellam Orrick here; my key {fake} lives in /gaia/gaia-instance/x"},
            {"role": "assistant", "content": "Hello Pellam Orrick."}]
    out = GroqAPIModel._sanitize_messages(None, msgs)
    assert fake not in out[1]["content"] and "[redacted]" in out[1]["content"]
    assert "Pellam" not in out[1]["content"] and "/gaia/gaia-instance" not in out[1]["content"]
    assert out[1]["content"].startswith("[person 1] here;")
    assert out[2]["content"] == "Hello [person 1]."
    assert out[0] == {"role": "system", "content": "You are GAIA."}


def test_plain_conversation_goes_as_is(registry):
    msgs = [{"role": "user", "content": "What's the boiling point of water at altitude?"}]
    assert GroqAPIModel._sanitize_messages(None, msgs)[0]["content"] == msgs[0]["content"]
