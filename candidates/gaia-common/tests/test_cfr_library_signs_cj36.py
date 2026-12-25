"""cj36: cfr_library runs as its own process; its calls to the engines are signed."""
from gaia_common.utils import cfr_library, service_auth


def test_main_installs_signing_before_it_calls_out(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(service_auth, "install_outbound_signing", lambda: order.append("sign") or True)
    monkeypatch.setattr(cfr_library, "sync", lambda m, k, d: order.append("sync") or
                        {"failed": [], "unchanged": [], "ingested": []})
    assert cfr_library.main(["--knowledge", str(tmp_path), "--dry-run"]) == 0
    assert order == ["sign", "sync"]
