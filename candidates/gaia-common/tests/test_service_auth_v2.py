"""Service signatures v2: boundary path matching, body + nonce in the MAC, the
log|enforce mode, no-key behaviour and outbound signing. Made-up keys only."""
import json
import logging
import time
import urllib.request

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from gaia_common.utils import service_auth as sa

KEY = b"test-key-not-real-0123456789abcdef"

# Shared with gaia-doctor's tests (its stdlib copy must produce the same bytes).
VECTOR = {
    "args": ("POST", "/maintenance/enter?x=1", b'{"reason":"test"}'),
    "ts": 1700000000, "nonce": "00112233aabbccdd",
    "v2": "v2:1700000000:00112233aabbccdd:1aa2e297c1f7d3dc4c7c59b30f2b74f59ac05dcf845fce624ff9ee47a05e8d41",
    "legacy": "1700000000:816bc18939a5953f828c75daabc3f2fd7ec357c8a57e81f9daecc977bd28a843",
}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("SERVICE_AUTH_MODE", raising=False)
    monkeypatch.delenv("GAIA_SERVICE_AUTH_DEV", raising=False)
    sa._NONCES.clear()
    yield
    sa._NONCES.clear()


def _keyed(monkeypatch, key=KEY):
    monkeypatch.setattr(sa, "_load_secret", lambda: key)


async def _echo(request: Request):
    body = await request.body()
    return JSONResponse({"path": request.url.path, "len": len(body)})


def _app(**kw):
    routes = [Route(p, _echo, methods=["GET", "POST", "DELETE"]) for p in (
        "/health", "/statusX", "/sessions/x", "/session", "/process_packet", "/jsonrpc",
        "/request_approval", "/config", "/host/holds", "/upload", "/")]
    app = Starlette(routes=routes)
    app.add_middleware(sa.AuthMiddleware, **kw)
    return TestClient(app)


def _signed_post(client, path, payload, key=KEY, **kw):
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    headers.update(sa.sign_headers("POST", path, body, secret=key, **kw))
    return client.post(path, content=body, headers=headers), body, headers


# ── matching ──────────────────────────────────────────────────────────

def test_path_boundary():
    assert sa.path_matches("/session", "/session")
    assert sa.path_matches("/session/abc", "/session")
    assert not sa.path_matches("/sessions/abc", "/session")
    assert not sa.path_matches("/statusX", "/status")
    assert sa.path_matches("/api/x", "/api/")
    assert sa.path_matches("/", "/")
    assert not sa.path_matches("/anything", "/")


def test_public_is_safe_methods_only():
    assert sa.path_is_public("/health", "GET")
    assert sa.path_is_public("/config", "GET")
    assert not sa.path_is_public("/config", "POST")
    assert not sa.path_is_public("/jsonrpc", "POST")
    assert not sa.path_is_public("/process_packet", "POST")
    assert not sa.path_is_public("/static_files/x", "GET")


# ── signing format ────────────────────────────────────────────────────

def test_vector():
    h = sa.sign_headers(*VECTOR["args"], secret=KEY, ts=VECTOR["ts"], nonce=VECTOR["nonce"])
    assert h[sa.AUTH_HEADER_V2] == VECTOR["v2"]
    assert h[sa.AUTH_HEADER] == VECTOR["legacy"]


def test_verify_binds_body_query_and_nonce():
    now = time.time()
    h = sa.sign_headers("POST", "/a?q=1", b"one", secret=KEY, ts=now)[sa.AUTH_HEADER_V2]
    assert sa.verify_v2(h, "POST", "/a", "q=2", b"one", False, secret=KEY, now=now) == sa.INVALID
    assert sa.verify_v2(h, "POST", "/a", "q=1", b"two", False, secret=KEY, now=now) == sa.INVALID
    assert sa.verify_v2(h, "POST", "/a", "q=1", b"one", False, secret=KEY, now=now) == sa.OK
    assert sa.verify_v2(h, "POST", "/a", "q=1", b"one", False, secret=KEY, now=now) == sa.REPLAY
    old = sa.sign_headers("GET", "/a", None, secret=KEY, ts=now - 120)[sa.AUTH_HEADER_V2]
    assert sa.verify_v2(old, "GET", "/a", "", None, True, secret=KEY, now=now) == sa.STALE


def test_no_key_never_validates(monkeypatch):
    monkeypatch.setattr(sa, "_load_secret", lambda: None)
    assert sa.validate_auth_header("", "POST", "/x") is False
    assert sa.auth_headers("POST", "/x") == {}


# ── middleware: enforce ───────────────────────────────────────────────

def test_enforce_refuses_unsigned_former_public_paths(monkeypatch):
    _keyed(monkeypatch)
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    c = _app()
    for path in ("/process_packet", "/jsonrpc", "/sessions/x", "/request_approval"):
        assert c.post(path, json={}).status_code == 401, path
    assert c.get("/statusX").status_code == 401
    assert c.get("/health").status_code == 200


def test_enforce_accepts_body_bound_signature_once(monkeypatch):
    _keyed(monkeypatch)
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    c = _app()
    r, body, headers = _signed_post(c, "/process_packet", {"a": 1})
    assert r.status_code == 200 and r.json()["len"] == len(body)
    assert c.post("/process_packet", content=body, headers=headers).status_code == 401  # nonce used
    _, _, h2 = _signed_post(c, "/jsonrpc", {"a": 1})
    other = c.post("/process_packet", content=b'{"a":2}', headers={**h2, "Content-Type": "application/json"})
    assert other.status_code == 401


def test_enforce_rejects_legacy_only_and_unsigned_body(monkeypatch):
    _keyed(monkeypatch)
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    c = _app()
    legacy = sa.sign_headers("POST", "/request_approval", None, secret=KEY)[sa.AUTH_HEADER]
    assert c.post("/request_approval", json={}, headers={sa.AUTH_HEADER: legacy}).status_code == 401
    unbound = sa.sign_headers("POST", "/request_approval", None, secret=KEY)
    assert c.post("/request_approval", json={"x": 1}, headers=unbound).status_code == 401
    # an UNSIGNED body hash is fine for an empty body or multipart
    assert c.post("/request_approval", headers=sa.sign_headers("POST", "/request_approval", None,
                                                               secret=KEY)).status_code == 200
    mp = sa.sign_headers("POST", "/upload", None, secret=KEY)
    assert c.post("/upload", files={"f": ("a.txt", b"hello")}, headers=mp).status_code == 200


def test_enforce_without_key_refuses_unless_dev(monkeypatch):
    monkeypatch.setattr(sa, "_load_secret", lambda: None)
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    c = _app()
    assert c.post("/process_packet", json={}).status_code == 401
    assert c.get("/health").status_code == 200
    monkeypatch.setenv("GAIA_SERVICE_AUTH_DEV", "1")
    assert c.post("/process_packet", json={}).status_code == 200


# ── middleware: log ───────────────────────────────────────────────────

def test_log_mode_lets_former_public_paths_through_and_logs(monkeypatch, caplog):
    _keyed(monkeypatch)
    c = _app()
    with caplog.at_level(logging.WARNING, logger="GAIA.ServiceAuth"):
        assert c.post("/process_packet", json={}).status_code == 200
        assert c.post("/jsonrpc", json={}).status_code == 200
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(sa.LOG_PREFIX)]
    assert any("/process_packet" in m and "missing" in m for m in lines)


def test_log_mode_keeps_refusing_what_was_already_protected(monkeypatch):
    _keyed(monkeypatch)
    c = _app()
    assert c.post("/request_approval", json={}).status_code == 401
    legacy = sa.sign_headers("POST", "/request_approval", None, secret=KEY)[sa.AUTH_HEADER]
    assert c.post("/request_approval", json={}, headers={sa.AUTH_HEADER: legacy}).status_code == 200
    r, _, _ = _signed_post(c, "/request_approval", {"k": "v"})
    assert r.status_code == 200


def test_log_mode_without_key_passes(monkeypatch, caplog):
    monkeypatch.setattr(sa, "_load_secret", lambda: None)
    c = _app()
    with caplog.at_level(logging.WARNING, logger="GAIA.ServiceAuth"):
        assert c.post("/request_approval", json={}).status_code == 200
    assert any(sa.NO_KEY in r.getMessage() for r in caplog.records)


def test_service_lists_and_exempt(monkeypatch):
    _keyed(monkeypatch)
    c = _app(public_paths={"/health"}, exempt_paths={"/host"}, legacy_open=True)
    assert c.post("/request_approval", json={}).status_code == 200   # log mode, was open
    assert c.post("/host/holds", json={}).status_code == 200
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    assert c.get("/config").status_code == 401
    assert c.post("/host/holds", json={}).status_code == 200          # own token check
    assert c.get("/health").status_code == 200


def test_root_entry_is_exact(monkeypatch):
    _keyed(monkeypatch)
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    c = _app(public_paths={"/", "/health"})
    assert c.get("/").status_code == 200
    assert c.get("/sessions/x").status_code == 401


# ── outbound ──────────────────────────────────────────────────────────

def test_httpx_calls_to_gaia_hosts_are_signed(monkeypatch):
    import httpx

    _keyed(monkeypatch)
    sa.install_outbound_signing()
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        client.post("http://gaia-core:6415/process_packet?x=1", json={"a": 1})
        client.get("http://example.org/x")
    signed, other = seen
    v2 = signed.headers[sa.AUTH_HEADER_V2]
    assert sa.verify_v2(v2, "POST", "/process_packet", "x=1", signed.content, False,
                        secret=KEY) == sa.OK
    assert sa.AUTH_HEADER_V2 not in other.headers


def test_urllib_handler_signs_bytes_body(monkeypatch):
    _keyed(monkeypatch)
    req = urllib.request.Request("http://gaia-doctor:6419/maintenance/enter", data=b'{"r":1}',
                                 method="POST")
    sa.UrllibSigningHandler().http_request(req)
    hdrs = {k.lower(): v for k, v in req.header_items()}
    assert sa.verify_v2(hdrs[sa.AUTH_HEADER_V2.lower()], "POST", "/maintenance/enter", "",
                        b'{"r":1}', False, secret=KEY) == sa.OK
    ext = urllib.request.Request("http://example.org/x")
    sa.UrllibSigningHandler().http_request(ext)
    assert not ext.has_header(sa.AUTH_HEADER_V2.capitalize())


def test_requests_calls_are_resigned_with_body(monkeypatch):
    requests = pytest.importorskip("requests")
    from requests.adapters import BaseAdapter

    _keyed(monkeypatch)
    sa.install_outbound_signing()
    seen = []

    class Capture(BaseAdapter):
        def send(self, request, **kw):
            seen.append(request)
            r = requests.Response()
            r.status_code = 200
            r._content = b"{}"
            return r

        def close(self):
            pass

    s = requests.Session()
    s.mount("http://", Capture())
    pre = sa.auth_headers("POST", "/request_approval")     # a caller's own, body-less signature
    s.post("http://gaia-mcp:8765/request_approval", json={"m": 1}, headers=pre)
    req = seen[0]
    assert sa.verify_v2(req.headers[sa.AUTH_HEADER_V2], "POST", "/request_approval", "",
                        req.body, False, secret=KEY) == sa.OK
