"""Operator login and the edge auth middleware in gaia-web."""

import logging
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from gaia_web import edge_auth
from gaia_web.main import app

TOKEN = "made-up-operator-token-for-tests-0123456789abcdef"
LOCAL = "http://localhost:6414"


@pytest.fixture
def token_file(tmp_path):
    p = tmp_path / "operator_token"
    p.write_text(TOKEN + "\n")
    edge_auth._failures.clear()
    edge_auth._last_logged.clear()
    with patch.dict(os.environ, {"WEB_OPERATOR_TOKEN_FILE": str(p)}):
        yield p


@pytest.fixture
def enforce(token_file):
    with patch.dict(os.environ, {"WEB_AUTH_MODE": "enforce"}):
        yield


@pytest.fixture
def web():
    return TestClient(app, base_url=LOCAL)


def _login(web):
    r = web.post("/login", json={"token": TOKEN}, headers={"X-GAIA-Dashboard": "1"})
    assert r.status_code == 200
    return r


class TestSession:
    def test_session_round_trip(self):
        v = edge_auth.make_session(TOKEN)
        assert edge_auth.session_valid(v, TOKEN)
        assert not edge_auth.session_valid(v, TOKEN + "x")
        assert not edge_auth.session_valid(v[:-1] + ("0" if v[-1] != "0" else "1"), TOKEN)

    def test_session_expires(self):
        v = edge_auth.make_session(TOKEN, now=1000.0)
        assert not edge_auth.session_valid(v, TOKEN, now=1000.0 + 31 * 86400)

    def test_short_token_disables_login(self, tmp_path):
        p = tmp_path / "short"
        p.write_text("tooshort")
        with patch.dict(os.environ, {"WEB_OPERATOR_TOKEN_FILE": str(p)}):
            assert edge_auth.operator_token() is None


class TestEnforce:
    def test_login_page_open(self, enforce, web):
        r = web.get("/login")
        assert r.status_code == 200
        assert "Operator token" in r.text

    def test_health_open(self, enforce, web):
        assert web.get("/health").status_code == 200

    def test_api_needs_login(self, enforce, web):
        r = web.get("/api/files/roots")
        assert r.status_code == 401
        assert r.headers["x-gaia-login"] == "required"

    def test_dashboard_redirects_to_login(self, enforce, web):
        r = web.get("/", headers={"Accept": "text/html"}, follow_redirects=False)
        assert r.status_code == 303
        assert r.headers["location"] == "/login"

    def test_static_needs_login(self, enforce, web):
        assert web.get("/static/app.js").status_code == 401

    def test_user_input_needs_login(self, enforce, web):
        r = web.post("/process_user_input?user_input=hi", headers={"X-GAIA-Dashboard": "1"})
        assert r.status_code == 401

    def test_wrong_token_refused(self, enforce, web):
        r = web.post("/login", json={"token": "wrong"}, headers={"X-GAIA-Dashboard": "1"})
        assert r.status_code == 401
        assert "set-cookie" not in r.headers

    def test_login_sets_strict_cookie(self, enforce, web):
        r = _login(web)
        cookie = r.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert web.get("/api/files/roots").status_code == 200

    def test_login_without_header_refused(self, enforce, web):
        r = web.post("/login", json={"token": TOKEN})
        assert r.status_code == 401

    def test_state_change_needs_dashboard_header(self, enforce, web):
        _login(web)
        r = web.post("/api/voice/whitelist", json={})
        assert r.status_code == 401
        r = web.post("/api/voice/whitelist", json={}, headers={"X-GAIA-Dashboard": "1"})
        assert r.status_code != 401

    def test_state_change_from_other_origin_refused(self, enforce, web):
        _login(web)
        r = web.post("/api/voice/whitelist", json={},
                     headers={"X-GAIA-Dashboard": "1", "Origin": "http://localhost:8000"})
        assert r.status_code == 401

    def test_bearer_token(self, enforce, web):
        assert web.get("/api/files/roots", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
        assert web.get("/api/files/roots", headers={"Authorization": "Bearer nope"}).status_code == 401

    def test_service_signature(self, enforce, web, tmp_path):
        from gaia_common.utils import service_auth
        key = tmp_path / "svc_key"
        key.write_text("made-up-service-key")
        service_auth._load_secret.cache_clear()
        try:
            with patch.dict(os.environ, {"GAIA_SERVICE_KEY_PATH": str(key)}), \
                 patch.object(service_auth, "_SECRET_PATHS", [str(key)]):
                service_auth._load_secret.cache_clear()
                h = service_auth.auth_headers("GET", "/api/files/roots")
                assert web.get("/api/files/roots", headers=h).status_code == 200
                assert web.get("/api/files/roots", headers={"X-GAIA-Auth": "1:bad"}).status_code == 401
        finally:
            service_auth._load_secret.cache_clear()

    def test_unsigned_header_without_key_is_not_a_credential(self, enforce, web):
        from gaia_common.utils import service_auth
        with patch.object(service_auth, "_load_secret", lambda: None):
            assert web.get("/api/files/roots", headers={"X-GAIA-Auth": "x:y"}).status_code == 401

    def test_websocket_refused_without_session(self, enforce, web):
        from starlette.websockets import WebSocketDisconnect
        with pytest.raises(WebSocketDisconnect) as exc:
            with web.websocket_connect("/api/terminal/ws?container=gaia-core",
                                       headers={"origin": LOCAL, "host": "localhost:6414"}) as ws:
                ws.receive_json()
        assert exc.value.code == 1008

    def test_login_lockout(self, enforce, web):
        for _ in range(edge_auth._MAX_FAILURES):
            web.post("/login", json={"token": "wrong"}, headers={"X-GAIA-Dashboard": "1"})
        r = web.post("/login", json={"token": TOKEN}, headers={"X-GAIA-Dashboard": "1"})
        assert r.status_code == 429

    def test_no_token_configured_refuses(self, web, tmp_path):
        edge_auth._failures.clear()
        with patch.dict(os.environ, {"WEB_AUTH_MODE": "enforce",
                                     "WEB_OPERATOR_TOKEN_FILE": str(tmp_path / "missing")}):
            assert web.get("/api/files/roots").status_code == 401
            r = web.post("/login", json={"token": TOKEN}, headers={"X-GAIA-Dashboard": "1"})
            assert r.status_code == 503


class TestLogMode:
    def test_log_mode_serves_and_logs(self, token_file, web, caplog):
        with patch.dict(os.environ, {"WEB_AUTH_MODE": "log"}), \
             caplog.at_level(logging.WARNING, logger="GAIA.Web.EdgeAuth"):
            assert web.get("/api/files/roots").status_code == 200
        assert any("harden-log: web-auth would refuse GET /api/files/roots" in r.getMessage()
                   for r in caplog.records)

    def test_log_mode_is_default(self, token_file, web):
        env = {k: v for k, v in os.environ.items() if k != "WEB_AUTH_MODE"}
        with patch.dict(os.environ, env, clear=True):
            assert web.get("/api/files/roots").status_code == 200


class TestStaticDotfiles:
    def test_dotfile_not_served(self, token_file, web):
        from pathlib import Path
        from gaia_web import main
        static = Path(main.static_dir)
        sf = next(r.app for r in app.routes if getattr(r, "path", "") == "/static")
        assert sf.lookup_path(".hidden") == ("", None)
        assert sf.lookup_path("sub/.git/config") == ("", None)
        assert sf.lookup_path("app.js")[1] is not None or not (static / "app.js").exists()
