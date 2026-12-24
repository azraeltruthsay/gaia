"""Host header allowlist for GAIA's HTTP services.

A request is served only when its Host header names this service: localhost,
127.0.0.1, ::1, the service's docker name (and its -candidate twin), the
container's hostname, the WireGuard address when WG_BIND is set, and anything
in TRUSTED_HOSTS_EXTRA. TRUSTED_HOSTS replaces the whole default list.

TRUSTED_HOST_MODE=log (default) serves every request and logs the ones enforce
would refuse; enforce answers them 400 (a websocket is closed before accept).
GET /health is always served, so a host-list mistake can't fail health checks.

Stdlib only at import time; the ASGI middleware needs no Starlette.
"""
from __future__ import annotations

import logging
import os
import socket
import time
from typing import Iterable, Optional

from gaia_common.utils.flag_defaults import trusted_host_mode

logger = logging.getLogger("GAIA.TrustedHost")

DEFAULT_HOSTS = ("localhost", "127.0.0.1", "::1")
EXEMPT_PATHS = frozenset({"/health"})
_LOG_EVERY_S = 300.0
_last_logged: dict = {}


def _split(raw: str) -> set:
    return {h.strip().lower() for h in (raw or "").split(",") if h.strip()}


def allowed_hosts(service: str = "") -> frozenset:
    """The host names this service answers to (no ports)."""
    explicit = _split(os.getenv("TRUSTED_HOSTS", ""))
    if explicit:
        hosts = set(explicit)
    else:
        hosts = set(DEFAULT_HOSTS)
        if service:
            base = service[: -len("-candidate")] if service.endswith("-candidate") else service
            hosts.update({base.lower(), f"{base}-candidate".lower()})
        try:
            hosts.add(socket.gethostname().lower())
        except OSError:
            pass
    hosts |= _split(os.getenv("TRUSTED_HOSTS_EXTRA", ""))
    hosts |= _split(os.getenv("WG_BIND", ""))
    return frozenset(hosts)


def host_name(header: Optional[str]) -> str:
    """The host part of a Host header, lower-cased, without port or brackets."""
    h = (header or "").strip().lower()
    if h.startswith("["):  # [::1]:6414
        end = h.find("]")
        return h[1:end] if end > 0 else ""
    if h.count(":") == 1:
        h = h.split(":", 1)[0]
    return h


def host_allowed(header: Optional[str], hosts: Iterable[str]) -> bool:
    name = host_name(header)
    if not name:
        return False
    for allowed in hosts:
        if allowed.startswith("*.") and name.endswith(allowed[1:]):
            return True
        if name == allowed:
            return True
    return False


def check_host(service: str, header: Optional[str], method: str, path: str,
               client: str = "?") -> bool:
    """True when the request may be served (always, in log mode)."""
    if path in EXEMPT_PATHS and method in ("GET", "HEAD"):
        return True
    if host_allowed(header, allowed_hosts(service)):
        return True
    mode = trusted_host_mode()
    key = (service, host_name(header), client)
    now = time.monotonic()
    if mode == "enforce" or now - _last_logged.get(key, -_LOG_EVERY_S) >= _LOG_EVERY_S:
        _last_logged[key] = now
        verb = "refused" if mode == "enforce" else "would refuse"
        logger.warning("harden-log: trusted-host %s Host=%r %s %s from %s (%s)",
                       verb, header, method, path, client, service)
    return mode != "enforce"


class TrustedHostMiddleware:
    """Pure ASGI: covers HTTP and websocket scopes."""

    def __init__(self, app, service: str = ""):
        self.app = app
        self.service = service

    async def __call__(self, scope, receive, send):
        if scope.get("type") not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        host = None
        for k, v in scope.get("headers") or ():
            if k == b"host":
                host = v.decode("latin-1")
                break
        client = (scope.get("client") or ("?",))[0]
        method = scope.get("method", "GET") if scope["type"] == "http" else "WEBSOCKET"
        if check_host(self.service, host, method, scope.get("path", ""), client):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b"Invalid host header"
        await send({"type": "http.response.start", "status": 400,
                    "headers": [(b"content-type", b"text/plain"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def install(app, service: str) -> None:
    """Add the middleware outermost on a FastAPI/Starlette app."""
    app.add_middleware(TrustedHostMiddleware, service=service)
