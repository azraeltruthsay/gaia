"""The shared service signing (gaia_common.utils.service_auth), loaded from the
mounted repo rather than copied here: one source for the HMAC.

GAIA_SERVICE_AUTH_PY names the file; the default is production gaia-common in
the read-only repo mount. A copy older than signature v2 is not used for the
middleware (it would refuse calls at once instead of logging them).
"""
import importlib.util
import logging
import os

log = logging.getLogger("gaia-monkey")

DEFAULT_PATH = "/gaia/GAIA_Project/gaia-common/gaia_common/utils/service_auth.py"
_cache: list = []


def load():
    """The service_auth module, or None when it can't be loaded."""
    if _cache:
        return _cache[0]
    mod = None
    path = os.environ.get("GAIA_SERVICE_AUTH_PY", DEFAULT_PATH)
    try:
        spec = importlib.util.spec_from_file_location("_gaia_service_auth", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception:
        log.warning("service auth module not loadable from %s; calls go unsigned", path)
        mod = None
    _cache.append(mod)
    return mod


def current():
    """The module if it has signature v2 (mode flag, boundary matching), else None."""
    mod = load()
    return mod if mod is not None and getattr(mod, "SERVICE_AUTH_VERSION", 1) >= 2 else None


def auth_headers(method: str, path: str, body=None) -> dict:
    mod = load()
    if mod is None:
        return {}
    try:
        if getattr(mod, "SERVICE_AUTH_VERSION", 1) >= 2:
            return mod.auth_headers(method, path, body)
        return mod.auth_headers(method, path)
    except Exception:
        return {}


def install(app) -> bool:
    """Signature check on every route but /health and /status, plus signing of
    this process's calls to gaia-* hosts. False when v2 isn't available."""
    mod = current()
    if mod is None or getattr(mod, "AuthMiddleware", None) is None:
        log.warning("service auth v2 not available; gaia-monkey routes stay open")
        return False
    app.add_middleware(mod.AuthMiddleware, public_paths={"/health", "/status"},
                       legacy_open=True, service="gaia-monkey")
    mod.install_outbound_signing()
    return True
