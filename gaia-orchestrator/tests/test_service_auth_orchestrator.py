"""Every orchestrator route but /health and /status checks the service
signature; the host bridge keeps its own token. Made-up key."""
import json

from fastapi.testclient import TestClient

from gaia_common.utils import service_auth as sa
from gaia_orchestrator import main as orch_main

KEY = b"test-key-not-real-0123456789abcdef"


def _client():
    # No lifespan: the managers aren't started, only the middleware is checked.
    return TestClient(orch_main.app)


def test_middleware_installed_with_orchestrator_lists():
    mw = [m for m in orch_main.app.user_middleware if m.cls is sa.AuthMiddleware]
    assert len(mw) == 1
    kw = mw[0].kwargs
    assert set(kw["public_paths"]) == {"/health", "/status"}
    assert set(kw["exempt_paths"]) == {"/host"}
    assert kw["legacy_open"] is True


def test_enforce_refuses_unsigned_state_change(monkeypatch):
    monkeypatch.setattr(sa, "_load_secret", lambda: KEY)
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    c = _client()
    assert c.post("/deploy/promote", json={"files": []}).status_code == 401
    assert c.get("/consciousness/matrix").status_code == 401
    assert c.get("/health").status_code == 200
    body = json.dumps({"files": []}).encode()
    hdrs = {"Content-Type": "application/json", **sa.sign_headers("POST", "/deploy/promote", body, secret=KEY)}
    assert c.post("/deploy/promote", content=body, headers=hdrs).status_code != 401
    # host bridge: no service signature asked; its own token check answers
    # (503 here: no token is configured in the test)
    r = c.post("/host/notice/cancel")
    assert r.status_code == 503 and "host bridge token" in r.text


def test_log_mode_passes_unsigned(monkeypatch):
    monkeypatch.setattr(sa, "_load_secret", lambda: KEY)
    monkeypatch.delenv("SERVICE_AUTH_MODE", raising=False)
    assert _client().get("/consciousness/matrix").status_code != 401
