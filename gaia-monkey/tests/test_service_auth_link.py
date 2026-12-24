"""gaia-monkey checks service signatures on every route but /health and
/status, with the shared module loaded by file path. Made-up key.

Needs GAIA_SERVICE_AUTH_PY pointing at a v2 service_auth.py; skipped otherwise."""
import importlib
import json
import os

import pytest

PATH = os.environ.get("GAIA_SERVICE_AUTH_PY", "")
pytestmark = pytest.mark.skipif(not PATH or not os.path.exists(PATH),
                                reason="no service_auth.py to load")

KEY = b"test-key-not-real-0123456789abcdef"


@pytest.fixture
def app_client(monkeypatch):
    from fastapi.testclient import TestClient

    from gaia_monkey import service_auth_link
    service_auth_link._cache.clear()
    sa = service_auth_link.current()
    assert sa is not None
    monkeypatch.setattr(sa, "_load_secret", lambda: KEY)
    import gaia_monkey.main as main
    main = importlib.reload(main)
    return TestClient(main.app), sa


def test_enforce_refuses_unsigned_post(app_client, monkeypatch):
    client, sa = app_client
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    assert client.post("/config", json={"targets": []}).status_code == 401
    assert client.post("/chaos/drill", json={}).status_code == 401
    # hktt.7: the new gate routes are signed like the rest
    assert client.post("/serenity/run", json={}).status_code == 401
    assert client.post("/meditation/enter", json={}).status_code == 401
    assert client.get("/health").status_code == 200


def test_signed_call_reaches_route(app_client, monkeypatch):
    client, sa = app_client
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    body = json.dumps({}).encode()
    hdrs = {"Content-Type": "application/json", **sa.sign_headers("POST", "/meditation/exit", body, secret=KEY)}
    assert client.post("/meditation/exit", content=body, headers=hdrs).status_code != 401


def test_log_mode_is_default(app_client, monkeypatch):
    client, sa = app_client
    monkeypatch.delenv("SERVICE_AUTH_MODE", raising=False)
    assert client.get("/simon/status").status_code != 401
