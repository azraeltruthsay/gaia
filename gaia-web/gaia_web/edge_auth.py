"""Operator login for gaia-web (the dashboard, /api/*, user input, websockets).

The operator signs in once at /login with a long random token kept in a docker
secret (/run/secrets/gaia_web_operator_token, or WEB_OPERATOR_TOKEN_FILE). That
sets a signed, HttpOnly, SameSite=Strict session cookie, so the browser carries
it from then on; nothing is stored server-side. Rotating the token ends every
session.

A request is let through when it carries one of:
  - the session cookie (a state-changing request must also send
    X-GAIA-Dashboard: 1 and, if it sends Origin, the same origin as its Host),
  - Authorization: Bearer <operator token> (scripts),
  - a valid X-GAIA-Auth service signature (other GAIA services).
Only /login, /logout and GET /health are open without one.

WEB_AUTH_MODE=log (default) lets everything through and logs, with the prefix
"harden-log:", what enforce would refuse. Pure ASGI, so websockets are covered.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from http.cookies import SimpleCookie
from typing import Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from gaia_common.utils.flag_defaults import web_auth_mode
from gaia_common.utils.trusted_host import allowed_hosts, host_allowed

logger = logging.getLogger("GAIA.Web.EdgeAuth")

COOKIE = "gaia_operator"
DASHBOARD_HEADER = "x-gaia-dashboard"
SERVICE = "gaia-web"
PUBLIC_EXACT = frozenset({"/login", "/logout", "/health"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
MIN_TOKEN_LEN = 32
_LOG_EVERY_S = 300.0
_last_logged: dict = {}

# ── Operator token ──────────────────────────────────────────────────────────

_token_cache: dict = {"path": None, "mtime": None, "token": None}


def _token_path() -> str:
    return os.getenv("WEB_OPERATOR_TOKEN_FILE", "/run/secrets/gaia_web_operator_token")


def operator_token() -> Optional[str]:
    """The operator token, or None when it isn't configured (or too short)."""
    path = _token_path()
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return None
    if _token_cache["path"] == path and _token_cache["mtime"] == mtime:
        return _token_cache["token"]
    try:
        with open(path, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError:
        token = ""
    if token and len(token) < MIN_TOKEN_LEN:
        logger.error("Operator token in %s is shorter than %d characters; login is off",
                     path, MIN_TOKEN_LEN)
        token = ""
    _token_cache.update(path=path, mtime=mtime, token=token or None)
    return token or None


def _session_key(token: str) -> bytes:
    return hashlib.sha256(b"gaia-web-session-key:" + token.encode()).digest()


def session_days() -> int:
    try:
        return max(1, int(os.getenv("WEB_SESSION_DAYS", "30")))
    except ValueError:
        return 30


def make_session(token: str, now: Optional[float] = None) -> str:
    exp = int((now or time.time()) + session_days() * 86400)
    nonce = secrets.token_urlsafe(12)
    msg = f"{exp}.{nonce}"
    sig = hmac.new(_session_key(token), msg.encode(), hashlib.sha256).hexdigest()
    return f"{msg}.{sig}"


def session_valid(value: Optional[str], token: Optional[str], now: Optional[float] = None) -> bool:
    if not value or not token:
        return False
    parts = value.split(".")
    if len(parts) != 3:
        return False
    exp, nonce, sig = parts
    expected = hmac.new(_session_key(token), f"{exp}.{nonce}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        return int(exp) > (now or time.time())
    except ValueError:
        return False


def token_matches(given: Optional[str], token: Optional[str]) -> bool:
    if not given or not token:
        return False
    return hmac.compare_digest(given.encode(), token.encode())


def session_cookie_header(value: str, secure: bool) -> str:
    parts = [f"{COOKIE}={value}", "Path=/", "HttpOnly", "SameSite=Strict",
             f"Max-Age={session_days() * 86400}"]
    if secure:
        parts.append("Secure")
    return "; ".join(parts)


def clear_cookie_header() -> str:
    return f"{COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"


# ── Request checks ──────────────────────────────────────────────────────────

def _service_signature_ok(header: Optional[str], method: str, path: str) -> bool:
    if not header:
        return False
    try:
        from gaia_common.utils.service_auth import _load_secret, validate_auth_header
    except ImportError:
        return False
    if _load_secret() is None:  # no key: a signature proves nothing
        return False
    return validate_auth_header(header, method, path)


def same_origin(origin: Optional[str], host: Optional[str]) -> bool:
    """Origin names exactly this Host (scheme aside), and the host is trusted."""
    if not origin or not host or origin == "null":
        return False
    netloc = urlsplit(origin).netloc.lower()
    return netloc == host.strip().lower() and host_allowed(host, allowed_hosts(SERVICE))


def _cookie_value(cookie_header: Optional[str]) -> Optional[str]:
    if not cookie_header:
        return None
    try:
        jar = SimpleCookie()
        jar.load(cookie_header)
    except Exception:
        return None
    morsel = jar.get(COOKIE)
    return morsel.value if morsel else None


def _bearer(auth: Optional[str]) -> Optional[str]:
    if auth and auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return None


def has_operator_session(headers: dict) -> bool:
    return session_valid(_cookie_value(headers.get("cookie")), operator_token())


def evaluate(scope_type: str, method: str, path: str, headers: dict) -> Optional[str]:
    """None when the request may proceed, else why enforce would refuse it."""
    token = operator_token()
    if _bearer(headers.get("authorization")) is not None:
        if token_matches(_bearer(headers.get("authorization")), token):
            return None
        return "wrong bearer token"
    if _service_signature_ok(headers.get("x-gaia-auth"), method, path):
        return None

    public = path in PUBLIC_EXACT
    if not public and not session_valid(_cookie_value(headers.get("cookie")), token):
        return "no operator session" if token else "no operator token configured"

    if scope_type == "websocket":
        if not same_origin(headers.get("origin"), headers.get("host")):
            return "websocket origin is not this host"
        return None
    if method not in SAFE_METHODS:
        if headers.get(DASHBOARD_HEADER) != "1":
            return "missing X-GAIA-Dashboard header"
        origin = headers.get("origin")
        if origin is not None and not same_origin(origin, headers.get("host")):
            return "origin is not this host"
    return None


def _log(reason: str, method: str, path: str, client: str, enforce: bool) -> None:
    route = "/".join(path.split("/")[:4])
    key = (reason, method, route, client)
    now = time.monotonic()
    if not enforce and now - _last_logged.get(key, -_LOG_EVERY_S) < _LOG_EVERY_S:
        return
    _last_logged[key] = now
    verb = "refused" if enforce else "would refuse"
    logger.warning("harden-log: web-auth %s %s %s from %s (%s)", verb, method, path, client, reason)


class EdgeAuthMiddleware:
    """Pure ASGI operator auth in front of every gaia-web route."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {}
        for k, v in scope.get("headers") or ():
            headers.setdefault(k.decode("latin-1").lower(), v.decode("latin-1"))
        method = scope.get("method", "GET") if kind == "http" else "GET"
        path = scope.get("path", "")
        reason = evaluate(kind, method, path, headers)
        if reason is None:
            return await self.app(scope, receive, send)

        enforce = web_auth_mode() == "enforce"
        client = (scope.get("client") or ("?",))[0]
        _log(reason, method if kind == "http" else "WEBSOCKET", path, client, enforce)
        if not enforce:
            return await self.app(scope, receive, send)

        if kind == "websocket":
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": 1008})
            return
        wants_page = (method == "GET" and "text/html" in headers.get("accept", "")
                      and not path.startswith("/api/"))
        if wants_page:
            await send({"type": "http.response.start", "status": 303,
                        "headers": [(b"location", b"/login"), (b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})
            return
        body = json.dumps({"error": "operator login required", "login": "/login"}).encode()
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"x-gaia-login", b"required"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


# ── Login routes ────────────────────────────────────────────────────────────

_MAX_FAILURES = 10
_FAILURE_WINDOW_S = 900.0
_failures: dict = {}


def _locked_out(client: str, now: float) -> bool:
    recent = [t for t in _failures.get(client, []) if now - t < _FAILURE_WINDOW_S]
    _failures[client] = recent
    return len(recent) >= _MAX_FAILURES


LOGIN_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GAIA Mission Control: sign in</title>
<style>
 body{font-family:system-ui,sans-serif;background:#111;color:#ddd;display:flex;
      min-height:100vh;align-items:center;justify-content:center;margin:0}
 form{background:#1c1c1c;padding:2rem;border-radius:8px;width:min(90vw,22rem)}
 input{width:100%;box-sizing:border-box;padding:.6rem;margin:.8rem 0;font-size:1rem}
 button{width:100%;padding:.6rem;font-size:1rem}
 #msg{color:#e88;min-height:1.2em}
</style></head><body>
<form id="f"><div>Operator token</div>
<input id="t" type="password" autocomplete="current-password" autofocus>
<button type="submit">Sign in</button><div id="msg"></div></form>
<script>
document.getElementById('f').addEventListener('submit', async (e) => {
  e.preventDefault();
  const r = await fetch('/login', {method: 'POST', credentials: 'same-origin',
    headers: {'Content-Type': 'application/json', 'X-GAIA-Dashboard': '1'},
    body: JSON.stringify({token: document.getElementById('t').value})});
  if (r.ok) { location.href = '/'; return; }
  let m = 'Sign-in failed (' + r.status + ')';
  try { m = (await r.json()).error || m; } catch (_) {}
  document.getElementById('msg').textContent = m;
});
</script></body></html>
"""


def build_router():
    router = APIRouter(tags=["login"])

    @router.get("/login", response_class=HTMLResponse)
    async def login_page():
        return HTMLResponse(LOGIN_PAGE, headers={"Cache-Control": "no-store"})

    @router.post("/login")
    async def login(request: Request):
        client = request.client.host if request.client else "?"
        now = time.monotonic()
        if _locked_out(client, now):
            return JSONResponse(status_code=429, content={"error": "Too many attempts; wait 15 minutes"})
        token = operator_token()
        if token is None:
            return JSONResponse(status_code=503, content={
                "error": "No operator token is configured (gaia_web_operator_token secret)"})
        try:
            given = (await request.json()).get("token")
        except Exception:
            given = None
        if not token_matches(given if isinstance(given, str) else None, token):
            _failures.setdefault(client, []).append(now)
            logger.warning("Operator login failed from %s", client)
            return JSONResponse(status_code=401, content={"error": "Wrong token"})
        _failures.pop(client, None)
        logger.info("Operator signed in from %s", client)
        resp = JSONResponse({"ok": True})
        resp.headers["set-cookie"] = session_cookie_header(
            make_session(token), secure=request.url.scheme == "https")
        return resp

    @router.post("/logout")
    async def logout():
        resp = JSONResponse({"ok": True})
        resp.headers["set-cookie"] = clear_cookie_header()
        return resp

    return router
