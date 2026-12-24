"""Host header allowlist (gaia_common.utils.trusted_host) and the mode flags."""

import asyncio
import logging
import os
from unittest.mock import patch

from gaia_common.utils import flag_defaults, trusted_host as th


def _env(**kw):
    base = {k: v for k, v in os.environ.items()
            if k not in ("TRUSTED_HOSTS", "TRUSTED_HOSTS_EXTRA", "WG_BIND", "TRUSTED_HOST_MODE")}
    base.update(kw)
    return patch.dict(os.environ, base, clear=True)


def test_default_hosts():
    with _env():
        hosts = th.allowed_hosts("gaia-core")
    assert {"localhost", "127.0.0.1", "::1", "gaia-core", "gaia-core-candidate"} <= hosts


def test_candidate_name_maps_to_both():
    with _env():
        hosts = th.allowed_hosts("gaia-web-candidate")
    assert {"gaia-web", "gaia-web-candidate"} <= hosts


def test_wireguard_and_extra_hosts():
    with _env(WG_BIND="10.9.8.1", TRUSTED_HOSTS_EXTRA="studio.lan, *.example.test"):
        hosts = th.allowed_hosts("gaia-web")
        assert th.host_allowed("10.9.8.1:6414", hosts)
        assert th.host_allowed("studio.lan", hosts)
        assert th.host_allowed("a.example.test", hosts)


def test_explicit_list_replaces_defaults():
    with _env(TRUSTED_HOSTS="only.example"):
        hosts = th.allowed_hosts("gaia-core")
    assert "localhost" not in hosts and "only.example" in hosts


def test_host_name_parsing():
    assert th.host_name("LocalHost:6414") == "localhost"
    assert th.host_name("[::1]:6414") == "::1"
    assert th.host_name("") == ""
    hosts = th.allowed_hosts("gaia-core")
    assert not th.host_allowed("rebind.example:6415", hosts)
    assert not th.host_allowed(None, hosts)


def test_modes_default_to_log():
    with _env():
        assert flag_defaults.trusted_host_mode() == "log"
    with _env(TRUSTED_HOST_MODE="ENFORCE"):
        assert flag_defaults.trusted_host_mode() == "enforce"
    with _env(TRUSTED_HOST_MODE="strict"):
        assert flag_defaults.trusted_host_mode() == "log"
    with patch.dict(os.environ, {"WEB_AUTH_MODE": "enforce"}):
        assert flag_defaults.web_auth_mode() == "enforce"
    with patch.dict(os.environ, {"TERMINAL_ENABLED": "0"}):
        assert flag_defaults.terminal_enabled() is False


def test_check_host_log_mode_serves_and_logs(caplog):
    th._last_logged.clear()
    with _env(), caplog.at_level(logging.WARNING, logger="GAIA.TrustedHost"):
        assert th.check_host("gaia-core", "rebind.example", "POST", "/process_packet", "1.2.3.4")
    assert any("harden-log: trusted-host would refuse" in r.getMessage() for r in caplog.records)


def test_check_host_enforce_refuses_but_health_passes():
    with _env(TRUSTED_HOST_MODE="enforce"):
        assert not th.check_host("gaia-core", "rebind.example", "GET", "/status")
        assert th.check_host("gaia-core", "rebind.example", "GET", "/health")
        assert th.check_host("gaia-core", "gaia-core:6415", "GET", "/status")


def _run_asgi(scope, mode):
    sent = []
    called = []

    async def app(scope, receive, send):
        called.append(scope["type"])

    async def receive():
        return {"type": "websocket.connect"}

    async def send(msg):
        sent.append(msg)

    mw = th.TrustedHostMiddleware(app, service="gaia-core")
    with _env(TRUSTED_HOST_MODE=mode):
        asyncio.run(mw(scope, receive, send))
    return called, sent


def test_middleware_http_and_websocket():
    http = {"type": "http", "method": "GET", "path": "/x", "headers": [(b"host", b"other.example")]}
    called, sent = _run_asgi(http, "enforce")
    assert not called and sent[0]["status"] == 400
    called, sent = _run_asgi(http, "log")
    assert called == ["http"] and not sent
    ws = {"type": "websocket", "path": "/ws", "headers": [(b"host", b"other.example")]}
    called, sent = _run_asgi(ws, "enforce")
    assert not called and sent == [{"type": "websocket.close", "code": 1008}]
    ok = {"type": "http", "method": "GET", "path": "/x", "headers": [(b"host", b"localhost:6415")]}
    called, _ = _run_asgi(ok, "enforce")
    assert called == ["http"]
