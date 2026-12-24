"""The doctor signs its calls and checks signatures on its POST routes in the
same v2 format as gaia_common.utils.service_auth. Made-up key."""
import json
import sys
import threading
import time
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doctor  # noqa: E402

KEY = b"test-key-not-real-0123456789abcdef"

# Same vector as candidates/gaia-common/tests/test_service_auth_v2.py.
VECTOR_V2 = "v2:1700000000:00112233aabbccdd:1aa2e297c1f7d3dc4c7c59b30f2b74f59ac05dcf845fce624ff9ee47a05e8d41"
VECTOR_LEGACY = "1700000000:816bc18939a5953f828c75daabc3f2fd7ec357c8a57e81f9daecc977bd28a843"


def test_vector_matches_shared_format():
    h = doctor.svc_sign_headers("POST", "/maintenance/enter?x=1", b'{"reason":"test"}',
                                key=KEY, ts=1700000000, nonce="00112233aabbccdd")
    assert h["X-GAIA-Auth-V2"] == VECTOR_V2
    assert h["X-GAIA-Auth"] == VECTOR_LEGACY


def test_verify_body_and_replay():
    doctor._svc_nonces.clear()
    now = time.time()
    v2 = doctor.svc_sign_headers("POST", "/surgeon/reject", b"{}", key=KEY, ts=now)["X-GAIA-Auth-V2"]
    assert doctor.svc_verify(v2, "POST", "/surgeon/reject", "", b'{"a":1}', False, key=KEY, now=now) == "invalid"
    assert doctor.svc_verify(v2, "POST", "/surgeon/reject", "", b"{}", False, key=KEY, now=now) == "ok"
    assert doctor.svc_verify(v2, "POST", "/surgeon/reject", "", b"{}", False, key=KEY, now=now) == "replayed-nonce"


def test_signing_handler_only_for_gaia_hosts(monkeypatch):
    monkeypatch.setattr(doctor, "_svc_key", lambda: KEY)
    req = urllib.request.Request("http://gaia-orchestrator:6410/deploy/promote", data=b"{}", method="POST")
    doctor._SvcSigningHandler().http_request(req)
    assert req.has_header("X-gaia-auth-v2")
    ext = urllib.request.Request("http://elasticsearch:9200/_cluster/health")
    doctor._SvcSigningHandler().http_request(ext)
    assert not ext.has_header("X-gaia-auth-v2")


@pytest.fixture
def server(monkeypatch, tmp_path):
    entered = []
    monkeypatch.setattr(doctor, "_svc_key", lambda: KEY)
    monkeypatch.setattr(doctor, "enter_maintenance",
                        lambda reason, entered_by, ttl_seconds: entered.append(ttl_seconds) or {"ttl_seconds": ttl_seconds})
    doctor._svc_nonces.clear()
    srv = HTTPServer(("127.0.0.1", 0), doctor.DoctorHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", entered
    srv.shutdown()


def _post(url, body, headers=None):
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_post_requires_signature_in_enforce(server, monkeypatch):
    base, entered = server
    monkeypatch.setenv("SERVICE_AUTH_MODE", "enforce")
    body = json.dumps({"reason": "t", "ttl_seconds": 60}).encode()
    assert _post(base + "/maintenance/enter", body)[0] == 401
    assert entered == []
    signed = doctor.svc_sign_headers("POST", "/maintenance/enter", body, key=KEY)
    assert _post(base + "/maintenance/enter", body, signed)[0] == 200
    assert entered == [60]


def test_log_mode_lets_unsigned_post_through(server, monkeypatch):
    base, entered = server
    monkeypatch.delenv("SERVICE_AUTH_MODE", raising=False)
    assert _post(base + "/maintenance/enter", b'{"ttl_seconds": 30}')[0] == 200
    assert entered == [30]


def test_maintenance_ttl_is_clamped(server, monkeypatch):
    base, entered = server
    monkeypatch.delenv("SERVICE_AUTH_MODE", raising=False)
    _post(base + "/maintenance/enter", json.dumps({"ttl_seconds": 315360000}).encode())
    assert entered == [doctor.MAINTENANCE_TTL_MAX_SECONDS]
