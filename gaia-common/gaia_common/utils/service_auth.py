"""GAIA Inter-Service Authentication — HMAC-signed requests between services.

The shared secret is the Docker secret /run/secrets/gaia_service_key (or
GAIA_SERVICE_KEY_PATH / GAIA_SERVICE_KEY). All GAIA services share one key.

Signature (v2), sent as ``X-GAIA-Auth-V2: v2:<ts>:<nonce>:<hex>``::

    HMAC-SHA256(key, "gaia-svc/v2\\n<ts>\\n<nonce>\\n<METHOD>\\n<path>\\n<query>\\n<body>")

``path`` is the decoded URL path, ``query`` the raw query string (no "?"),
``body`` the SHA-256 hex of the request body, or ``UNSIGNED`` when the signer
could not hash it (accepted only for an empty or multipart body). A nonce is
accepted once within the timestamp window.

The older header ``X-GAIA-Auth: <ts>:<hex>`` over "<ts>:<METHOD>:<path>" is
still sent and, in log mode, still accepted, so services can be updated one at
a time. In enforce mode only a valid v2 signature passes.

SERVICE_AUTH_MODE (flag_defaults.service_auth_mode, default log):
    log      calls go through; what enforce would refuse is logged at WARNING
             with the prefix "harden-log:" (routes that already required a
             signature keep requiring one)
    enforce  calls without a valid v2 signature on a non-public route get 401;
             a service with no key refuses them too unless GAIA_SERVICE_AUTH_DEV=1

Client use:
    install_outbound_signing()      # once at startup: signs every httpx,
                                    # requests and urllib call to a gaia-* host
    headers = sign_headers("POST", "/path?q=1", body_bytes)

Server use:
    app.add_middleware(AuthMiddleware)                       # default public set
    app.add_middleware(AuthMiddleware, public_paths={"/health"}, legacy_open=True)

This file is self-contained (stdlib, optional starlette/httpx/requests) so a
service without gaia_common on its path can load it by file path.
"""

import hashlib
import hmac
import logging
import os
import secrets as _secrets
import threading
import time
import urllib.request
from functools import lru_cache
from typing import Dict, Iterable, Optional, Tuple
from urllib.parse import unquote, urlsplit

logger = logging.getLogger("GAIA.ServiceAuth")

SERVICE_AUTH_VERSION = 2

_SECRET_PATHS = [
    "/run/secrets/gaia_service_key",
    os.environ.get("GAIA_SERVICE_KEY_PATH", ""),
]

AUTH_HEADER = "X-GAIA-Auth"          # legacy "<ts>:<hex>"
AUTH_HEADER_V2 = "X-GAIA-Auth-V2"    # "v2:<ts>:<nonce>:<hex>"
UNSIGNED_BODY = "UNSIGNED"
LOG_PREFIX = "harden-log:"

_TIMESTAMP_TOLERANCE = 30
_MAX_BUFFERED_BODY = 64 * 1024 * 1024
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Public for safe methods (GET/HEAD/OPTIONS) only; matched at a path boundary.
# Services add their own (gaia-web) or pass their own set (orchestrator).
_PUBLIC_PATHS = {
    "/health", "/status", "/metrics", "/openapi.json", "/docs",
    "/favicon.ico", "/static",
    "/model/status", "/gpu/status", "/queue/status",
    "/immune", "/config",
}

# The prefix list services ran with before v2. Log mode keeps refusing exactly
# what this list refused, so turning v2 on changes nothing until enforce.
LEGACY_PUBLIC_PATHS = frozenset({
    "/health", "/status", "/metrics", "/openapi.json", "/docs",
    "/favicon.ico", "/static",
    "/model/status", "/gpu/status", "/queue/status",
    "/immune", "/config",
    "/process_packet", "/api/", "/session",
    "/sleep", "/wake", "/audio",
    "/jsonrpc",
    "/model/", "/cache/", "/adapter/",
    "/consciousness",
    "/engine",
    "/refresh_pool",
})


# ── Flags ─────────────────────────────────────────────────────────────

def service_auth_mode() -> str:
    try:
        from gaia_common.utils.flag_defaults import service_auth_mode as _m
        return _m()
    except ImportError:
        raw = os.getenv("SERVICE_AUTH_MODE", "log").strip().lower()
        return "enforce" if raw == "enforce" else "log"


def service_auth_dev() -> bool:
    try:
        from gaia_common.utils.flag_defaults import service_auth_dev as _d
        return _d()
    except ImportError:
        return os.getenv("GAIA_SERVICE_AUTH_DEV", "0").strip().lower() in {"1", "true", "yes", "on"}


# ── Key ───────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_secret() -> Optional[bytes]:
    """Load the shared service key from Docker secrets or env."""
    for path in _SECRET_PATHS:
        if path and os.path.exists(path):
            try:
                with open(path, "rb") as fh:
                    secret = fh.read().strip()
                if secret:
                    logger.info("Service auth key loaded from %s", path)
                    return secret
            except Exception:
                continue

    env_key = os.environ.get("GAIA_SERVICE_KEY")
    if env_key:
        logger.warning("Service auth key from env var (less secure than Docker secret)")
        return env_key.encode()

    logger.warning("No service auth key found — calls are unsigned; in enforce mode "
                   "protected routes refuse every call (GAIA_SERVICE_AUTH_DEV=1 for dev runs)")
    return None


# ── Path matching ─────────────────────────────────────────────────────

def path_matches(path: str, entry: str) -> bool:
    """`path` is `entry` or lies under it at a "/" boundary. "/" matches only "/"."""
    entry = entry.rstrip("/")
    if not entry:
        return path == "/"
    return path == entry or path.startswith(entry + "/")


def path_is_public(path: str, method: str = "GET",
                   public_paths: Optional[Iterable[str]] = None) -> bool:
    """Whether a request needs no service signature: a safe method on a path in
    `public_paths` (default: the module's public set)."""
    if (method or "GET").upper() not in _SAFE_METHODS:
        return False
    entries = _PUBLIC_PATHS if public_paths is None else public_paths
    return any(path_matches(path, p) for p in entries)


def _legacy_is_public(path: str, entries: Iterable[str]) -> bool:
    return any(path.startswith(p) for p in entries)


# ── Signing ───────────────────────────────────────────────────────────

def body_digest(body) -> str:
    if body is None:
        return UNSIGNED_BODY
    if isinstance(body, str):
        body = body.encode("utf-8")
    if isinstance(body, (bytes, bytearray, memoryview)):
        return hashlib.sha256(bytes(body)).hexdigest()
    return UNSIGNED_BODY


def _v2_message(ts: str, nonce: str, method: str, path: str, query: str, digest: str) -> bytes:
    return "\n".join(["gaia-svc/v2", ts, nonce, method.upper(), path, query, digest]).encode("utf-8")


def compute_v2(secret: bytes, ts: str, nonce: str, method: str, path: str,
               query: str, digest: str) -> str:
    return hmac.new(secret, _v2_message(ts, nonce, method, path, query, digest),
                    hashlib.sha256).hexdigest()


def _compute_hmac(secret: bytes, timestamp: str, method: str = "", path: str = "") -> str:
    """Legacy signature over "<ts>:<METHOD>:<path>"."""
    message = f"{timestamp}:{method}:{path}".encode()
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def _split_target(target: str) -> Tuple[str, str]:
    """A path ("/a?b=1") or URL into (decoded path, raw query)."""
    parts = urlsplit(target or "/")
    return unquote(parts.path or "/"), parts.query


def sign_headers(method: str, target: str, body=None, *, secret: Optional[bytes] = None,
                 ts: Optional[int] = None, nonce: Optional[str] = None) -> Dict[str, str]:
    """Both signature headers for one request, or {} with no key.

    `target` is a path (query allowed) or a full URL; `body` the exact bytes
    sent (None when the signer can't hash them)."""
    secret = secret if secret is not None else _load_secret()
    if not secret:
        return {}
    method = (method or "GET").upper()
    path, query = _split_target(target)
    ts_s = str(int(time.time()) if ts is None else int(ts))
    nonce = nonce or _secrets.token_hex(8)
    sig = compute_v2(secret, ts_s, nonce, method, path, query, body_digest(body))
    return {
        AUTH_HEADER_V2: f"v2:{ts_s}:{nonce}:{sig}",
        AUTH_HEADER: f"{ts_s}:{_compute_hmac(secret, ts_s, method, path)}",
    }


def auth_headers(method: str = "GET", path: str = "", body=None) -> Dict[str, str]:
    """Signature headers for an outbound request ({} if auth is disabled)."""
    return sign_headers(method, path or "/", body)


def sign_request(headers: dict, method: str = "GET", path: str = "", body=None) -> dict:
    """Add signature headers to an existing headers dict. Returns the dict."""
    headers.update(auth_headers(method, path, body))
    return headers


# ── Verification ──────────────────────────────────────────────────────

OK = "ok"
OK_LEGACY = "legacy-format"
MISSING = "missing"
INVALID = "invalid"
STALE = "stale"
REPLAY = "replayed-nonce"
BODY_UNBOUND = "body-not-signed"
NO_KEY = "no-key"

_NONCES: Dict[str, float] = {}
_NONCE_LOCK = threading.Lock()
_NONCE_CAP = 100_000


def _fresh(ts_str: str, now: float) -> bool:
    try:
        return abs(now - int(ts_str)) <= _TIMESTAMP_TOLERANCE
    except ValueError:
        return False


def _use_nonce(nonce: str, now: float) -> bool:
    """True the first time a nonce is seen within the window."""
    with _NONCE_LOCK:
        if len(_NONCES) > _NONCE_CAP or len(_NONCES) % 256 == 0:
            for n, t in list(_NONCES.items()):
                if now - t > 2 * _TIMESTAMP_TOLERANCE:
                    del _NONCES[n]
        if nonce in _NONCES:
            return False
        _NONCES[nonce] = now
        return True


def parse_v2(value: str) -> Optional[Tuple[str, str, str]]:
    parts = (value or "").split(":")
    if len(parts) != 4 or parts[0] != "v2" or not parts[2] or len(parts[3]) != 64:
        return None
    return parts[1], parts[2], parts[3]


def verify_v2(value: str, method: str, path: str, query: str, body: Optional[bytes],
              body_unsigned_ok: bool, secret: Optional[bytes] = None,
              now: Optional[float] = None) -> str:
    """Check a v2 header. `body` is the received body (None if not read);
    `body_unsigned_ok`: an UNSIGNED body hash is acceptable for this request."""
    secret = secret if secret is not None else _load_secret()
    if not secret:
        return NO_KEY
    parsed = parse_v2(value)
    if parsed is None:
        return MISSING if not value else INVALID
    ts_s, nonce, sig = parsed
    now = time.time() if now is None else now
    if not _fresh(ts_s, now):
        return STALE
    digest = UNSIGNED_BODY
    signed_unsigned = hmac.compare_digest(
        sig, compute_v2(secret, ts_s, nonce, method, path, query, UNSIGNED_BODY))
    if not signed_unsigned:
        digest = body_digest(body if body is not None else b"")
        if not hmac.compare_digest(sig, compute_v2(secret, ts_s, nonce, method, path, query, digest)):
            return INVALID
    if not _use_nonce(nonce, now):
        return REPLAY
    if signed_unsigned and not body_unsigned_ok:
        return BODY_UNBOUND
    return OK


def validate_auth_header(header_value: str, method: str = "", path: str = "") -> bool:
    """Validate a legacy X-GAIA-Auth value ("<ts>:<hex>"). False with no key."""
    secret = _load_secret()
    if not secret or not header_value:
        return False
    parts = header_value.split(":", 1)
    if len(parts) != 2:
        return False
    timestamp_str, signature = parts
    if not _fresh(timestamp_str, time.time()):
        return False
    expected = _compute_hmac(secret, timestamp_str, method, path)
    return hmac.compare_digest(signature, expected)


def harden_log(service: str, method: str, path: str, client: str, reason: str) -> None:
    logger.warning("%s service-auth %s would refuse %s %s from %s (%s)",
                   LOG_PREFIX, service or "?", method, path, client or "?", reason)


# ── ASGI middleware ───────────────────────────────────────────────────

def _header(scope, name: str) -> str:
    want = name.lower().encode("latin-1")
    for k, v in scope.get("headers") or []:
        if k.lower() == want:
            return v.decode("latin-1")
    return ""


def _unsigned_ok(scope, method: str) -> bool:
    ctype = _header(scope, "content-type").lower()
    if ctype.startswith("multipart/"):
        return True
    clen = _header(scope, "content-length").strip()
    has_body = bool(_header(scope, "transfer-encoding")) or (clen not in ("", "0"))
    return not has_body


class AuthMiddleware:
    """Checks service signatures on every non-public HTTP request.

    public_paths: entries public for GET/HEAD/OPTIONS (default: the module set,
        read at construction, including any service additions)
    exempt_paths: entries passed through for every method because the route
        checks its own credential (e.g. the orchestrator's host bridge)
    legacy_open: the service had no signature check before v2, so log mode
        refuses nothing there
    """

    def __init__(self, app, public_paths: Optional[Iterable[str]] = None,
                 exempt_paths: Iterable[str] = (), legacy_open: bool = False,
                 service: str = ""):
        self.app = app
        self.public = frozenset(_PUBLIC_PATHS if public_paths is None else public_paths)
        self.exempt = frozenset(exempt_paths)
        self.legacy_open = legacy_open
        self.legacy_public = LEGACY_PUBLIC_PATHS | (
            frozenset(_PUBLIC_PATHS) if public_paths is None else frozenset(public_paths))
        self.service = service or os.environ.get("HOSTNAME", "")

    def _legacy_refuses(self, path: str) -> bool:
        return not self.legacy_open and not _legacy_is_public(path, self.legacy_public)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "/")
        if any(path_matches(path, p) for p in self.exempt) or path_is_public(path, method, self.public):
            await self.app(scope, receive, send)
            return

        client = (scope.get("client") or ("?",))[0]
        mode = service_auth_mode()
        secret = _load_secret()
        if not secret:
            if mode == "enforce" and not service_auth_dev():
                await self._refuse(send, method, path, client, NO_KEY)
                return
            if mode != "enforce":
                harden_log(self.service, method, path, client, NO_KEY)
            await self.app(scope, receive, send)
            return

        query = (scope.get("query_string") or b"").decode("latin-1")
        v2 = _header(scope, AUTH_HEADER_V2)
        body: Optional[bytes] = None
        replay_receive = receive
        verdict = MISSING
        if v2:
            parsed = parse_v2(v2)
            needs_body = parsed is not None and not hmac.compare_digest(
                parsed[2], compute_v2(secret, parsed[0], parsed[1], method, path, query, UNSIGNED_BODY))
            if needs_body:
                body, replay_receive, too_big = await _buffer_body(receive)
                if too_big:
                    verdict = INVALID
            if verdict == MISSING:
                verdict = verify_v2(v2, method, path, query, body,
                                    _unsigned_ok(scope, method), secret=secret)
        if verdict != OK:
            legacy = _header(scope, AUTH_HEADER)
            if verdict in (MISSING, INVALID, STALE) and legacy and validate_auth_header(legacy, method, path):
                verdict = OK_LEGACY

        if verdict == OK:
            await self.app(scope, replay_receive, send)
            return
        if mode == "enforce":
            await self._refuse(send, method, path, client, verdict)
            return
        if verdict in (MISSING, INVALID, STALE) and self._legacy_refuses(path):
            await self._refuse(send, method, path, client, verdict)
            return
        harden_log(self.service, method, path, client, verdict)
        await self.app(scope, replay_receive, send)

    async def _refuse(self, send, method, path, client, reason):
        logger.warning("Service auth REJECTED: %s %s (from %s, %s)", method, path, client, reason)
        body = b'{"error":"Invalid or missing service authentication"}'
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


async def _buffer_body(receive):
    """Read the whole request body; return (body, receive replaying it, too_big)."""
    chunks = []
    size = 0
    too_big = False
    more = True
    while more:
        msg = await receive()
        if msg.get("type") != "http.request":
            chunks_msg = msg
            async def _replay_disc():
                return chunks_msg
            return b"".join(chunks), _replay_disc, too_big
        part = msg.get("body", b"")
        size += len(part)
        if size > _MAX_BUFFERED_BODY:
            too_big = True
        chunks.append(part)
        more = msg.get("more_body", False)
    body = b"".join(chunks)
    sent = False

    async def replay():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return body, replay, too_big


def validate_request(request) -> bool:
    """Whether a Starlette request carries a valid signature or is public.

    Checks the v2 header with an UNSIGNED body only (no body access here);
    prefer AuthMiddleware."""
    url = getattr(request, "url", None)
    path = str(url.path) if url is not None and hasattr(url, "path") else "/"
    method = getattr(request, "method", "GET")
    if path_is_public(path, method):
        return True
    headers = getattr(request, "headers", {}) or {}
    v2 = headers.get(AUTH_HEADER_V2) or headers.get(AUTH_HEADER_V2.lower())
    if v2:
        query = str(url.query) if url is not None and hasattr(url, "query") else ""
        return verify_v2(v2, method, path, query, None, True) == OK
    if service_auth_mode() == "enforce":
        return False
    legacy = headers.get(AUTH_HEADER) or headers.get(AUTH_HEADER.lower())
    return validate_auth_header(legacy or "", method, path)


# ── Outbound signing (every gaia-* call from this process) ────────────

def _sign_host(host: str) -> bool:
    host = (host or "").split(":")[0].lower()
    if host.startswith("gaia-"):
        return True
    extra = os.environ.get("GAIA_SIGN_HOSTS", "")
    return bool(host) and host in {h.strip().lower() for h in extra.split(",") if h.strip()}


class UrllibSigningHandler(urllib.request.BaseHandler):
    """Adds signature headers to urllib requests bound for a gaia-* host."""
    handler_order = 900

    def http_request(self, req):
        try:
            data = req.data if isinstance(req.data, (bytes, bytearray)) else None
            presigned = req.has_header(AUTH_HEADER_V2.capitalize())
            if _sign_host(req.host) and not (presigned and req.data is not None and data is None):
                for k in (AUTH_HEADER_V2, AUTH_HEADER):
                    req.headers.pop(k.capitalize(), None)
                for k, v in sign_headers(req.get_method(), req.selector, data).items():
                    req.add_unredirected_header(k, v)
        except Exception:
            logger.debug("service auth: could not sign urllib request", exc_info=True)
        return req

    https_request = http_request


_INSTALLED = False
_INSTALL_LOCK = threading.Lock()


def _httpx_sign(request) -> None:
    try:
        if not _sign_host(request.url.host):
            return
        try:
            body = request.content
        except Exception:
            body = None   # an unread stream: sign it as UNSIGNED
        if body is None and AUTH_HEADER_V2 in request.headers:
            return        # the caller signed it already
        query = request.url.query.decode("latin-1")
        target = request.url.raw_path.decode("latin-1").split("?", 1)[0] + (("?" + query) if query else "")
        request.headers.update(sign_headers(request.method, target, body))
    except Exception:
        logger.debug("service auth: could not sign httpx request", exc_info=True)


def install_outbound_signing() -> bool:
    """Sign every outbound httpx, requests and urllib call to a gaia-* host
    (plus GAIA_SIGN_HOSTS) from this process. Idempotent; a no-op without a key
    except that the hooks stay in place and sign once a key appears."""
    global _INSTALLED
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        try:
            existing = getattr(urllib.request, "_opener", None)
            if existing is None:
                urllib.request.install_opener(urllib.request.build_opener(UrllibSigningHandler()))
            else:
                existing.add_handler(UrllibSigningHandler())
        except Exception:
            logger.warning("service auth: urllib signing not installed", exc_info=True)
        try:
            import httpx

            if not getattr(httpx.Client.send, "_gaia_signed", False):
                _orig_send = httpx.Client.send
                _orig_asend = httpx.AsyncClient.send

                def send(self, request, *a, **kw):
                    _httpx_sign(request)
                    return _orig_send(self, request, *a, **kw)

                async def asend(self, request, *a, **kw):
                    _httpx_sign(request)
                    return await _orig_asend(self, request, *a, **kw)

                send._gaia_signed = True
                asend._gaia_signed = True
                httpx.Client.send = send
                httpx.AsyncClient.send = asend
        except ImportError:
            pass
        try:
            import requests

            if not getattr(requests.Session.send, "_gaia_signed", False):
                _orig_rsend = requests.Session.send

                def rsend(self, request, **kw):
                    try:
                        host = urlsplit(request.url).netloc
                        body = request.body if isinstance(request.body, (bytes, str)) else None
                        unhashable = request.body is not None and body is None
                        if _sign_host(host) and not (unhashable and AUTH_HEADER_V2 in request.headers):
                            request.headers.update(sign_headers(request.method, request.path_url, body))
                    except Exception:
                        logger.debug("service auth: could not sign requests call", exc_info=True)
                    return _orig_rsend(self, request, **kw)

                rsend._gaia_signed = True
                requests.Session.send = rsend
        except ImportError:
            pass
        _INSTALLED = True
        return True


# ── Key Generation Utility ────────────────────────────────────────────

def generate_key(length: int = 32) -> str:
    """Generate a random service key. Call once at initial setup."""
    return _secrets.token_hex(length)
