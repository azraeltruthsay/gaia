"""2nzm.6: the tiers Azrael approved are the ones enforced until he adopts new ones."""
import json

import pytest

from gaia_common.utils import domain_tools as dt
from gaia_mcp import authority_pin as ap


@pytest.fixture
def pin(tmp_path, monkeypatch):
    monkeypatch.setattr(ap, "PIN_PATH", tmp_path / "pinned.json")
    monkeypatch.setattr(ap, "ADOPTIONS_PATH", tmp_path / "adoptions.jsonl")
    (tmp_path / "key").write_text("k1")
    monkeypatch.setattr(ap, "KEY_PATHS", (str(tmp_path / "key"),))
    yield tmp_path
    dt.set_pin(None)
    ap._sensitive_refresh()


def _loosen(monkeypatch, domain, action, tier="T1"):
    spec = dict(dt.DOMAIN_TOOLS[domain]["actions"][action])
    spec.pop("sensitive", None)
    spec["authority"] = tier
    monkeypatch.setitem(dt.DOMAIN_TOOLS[domain]["actions"], action, spec)


def test_first_start_pins_unconfirmed(pin):
    st = ap.apply()
    assert st["status"] == "matches" and st["by"] == ap.FIRST_START and not st["confirmed"]
    assert "Confirms the tiers pinned on first start" in ap.changes_text()


def test_a_loosening_in_code_waits_for_azrael(pin, monkeypatch):
    from gaia_mcp import tools
    ap.apply()
    _loosen(monkeypatch, "study", "adapter_delete")
    st = ap.apply()
    assert st["status"] == "differs"
    assert st["changes"][0] == {"what": "study.adapter_delete", "pinned": "T3", "code": "T1", "change": "loosened"}
    assert dt.authority_of("study", "adapter_delete") == "T3" and dt.is_sensitive("study", "adapter_delete")
    assert "adapter_delete" in tools.SENSITIVE_TOOLS
    out = ap.adopt()
    assert out["ok"] and ap.state()["status"] == "matches" and ap.state()["confirmed"]
    assert dt.authority_of("study", "adapter_delete") == "T1" and "adapter_delete" not in tools.SENSITIVE_TOOLS
    rec = json.loads((pin / "adoptions.jsonl").read_text().splitlines()[-1])
    assert rec["tier"] == "T3" and rec["hash"] == out["adopted"] and rec["changes"][0]["change"] == "loosened"


def test_a_tightening_holds_at_once(pin, monkeypatch):
    ap.apply()
    _loosen(monkeypatch, "study", "adapter_list", "T2")
    st = ap.apply()
    assert st["changes"][0]["change"] == "tightened" and dt.authority_of("study", "adapter_list") == "T2"


def test_a_new_action_is_t3_until_adopted(pin, monkeypatch):
    ap.apply()
    monkeypatch.setitem(dt.DOMAIN_TOOLS["study"]["actions"], "adapter_wipe",
                        {"params": {}, "maps_to": "adapter_wipe", "writes": True})
    ap.apply()
    assert dt.authority_of("study", "adapter_wipe") == "T3"


def test_a_forged_pin_is_not_trusted(pin, monkeypatch):
    ap.apply()
    raw = json.loads((pin / "pinned.json").read_text())
    raw["tiers"]["study.adapter_delete"] = "T1"
    (pin / "pinned.json").write_text(json.dumps(raw))
    st = ap.apply()
    assert st["status"] == "untrusted"
    assert dt.authority_of("web", "search") == "T3" and dt.authority_of("study", "adapter_delete") == "T3"


def test_another_key_is_not_trusted(pin, monkeypatch):
    ap.apply()
    (pin / "key").write_text("k2")
    assert ap.apply()["status"] == "untrusted"


def test_no_key_leaves_the_code_unpinned(pin, monkeypatch):
    monkeypatch.setattr(ap, "KEY_PATHS", (str(pin / "missing"),))
    assert ap.apply()["status"] == "no key" and dt._PINNED is None
    assert ap.adopt()["ok"] is False


def test_the_pin_is_blast_shielded(approval_store):
    with pytest.raises(ValueError):
        approval_store._validate_path("/shared/authority/pinned.json")


def test_adopting_is_t3():
    assert dt.authority_of("manage", "adopt_authority") == "T3" and dt.is_sensitive("manage", "adopt_authority")
