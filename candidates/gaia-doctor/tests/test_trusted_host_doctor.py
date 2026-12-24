"""The doctor's HTTP server answers only requests whose Host names it
(TRUSTED_HOST_MODE=enforce); log mode serves them and logs."""
import http.client
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doctor  # noqa: E402


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), doctor.DoctorHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _get(port, path, host):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("GET", path, skip_host=True)
    conn.putheader("Host", host)
    conn.endheaders()
    resp = conn.getresponse()
    resp.read()
    conn.close()
    return resp.status


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("TRUSTED_HOSTS", "TRUSTED_HOSTS_EXTRA", "WG_BIND"):
        monkeypatch.delenv(k, raising=False)


def test_enforce_refuses_foreign_host(server, clean_env, monkeypatch):
    monkeypatch.setenv("TRUSTED_HOST_MODE", "enforce")
    assert _get(server, "/irritations", "rebind.example:6419") == 400
    assert _get(server, "/irritations", "localhost:6419") == 200
    assert _get(server, "/irritations", "gaia-doctor:6419") == 200
    assert _get(server, "/health", "rebind.example") == 200


def test_log_mode_serves(server, clean_env, monkeypatch):
    monkeypatch.setenv("TRUSTED_HOST_MODE", "log")
    assert _get(server, "/irritations", "rebind.example:6419") == 200
