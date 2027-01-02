#!/usr/bin/env python3
"""
gaia-doctor — Persistent HA watchdog service.

Monitors GAIA service health and automatically restarts crashed or
misconfigured HA candidates via docker compose with the HA overlay.

Zero external dependencies — stdlib only.
"""

import ast
import difflib
import hashlib
import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime, timezone, timedelta
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen, Request

# Cognitive test battery (stdlib only — lives alongside doctor.py)
try:
    from cognitive_test_battery import run_battery as _run_cognitive_battery, get_test_metadata as _get_test_metadata, generate_rubric as _generate_rubric
    from cognitive_test_battery import is_tool_dispatch as _is_tool_dispatch
    _BATTERY_AVAILABLE = True
except ImportError:
    _BATTERY_AVAILABLE = False
    _is_tool_dispatch = None

# i8cd: what an alignment result measured, and the alignment run itself
try:
    import alignment_context as _actx
except ImportError:
    _actx = None
try:
    import alignment_run as _alignment_run
except ImportError:
    _alignment_run = None


def _resolve_battery_target(target) -> tuple:
    """(tier, source): explicit, or the voice of the current gear (i8cd.2)."""
    if _actx is None:
        if not target:
            raise ValueError("no target given: pass target=core|prime")
        return str(target).lower(), "explicit"
    return _actx.resolve_target(target)

# Error registry (lazy import — stdlib-safe, lives in gaia-common)
_error_registry = None

def _get_error_registry():
    """Lazy-import the GAIA error registry to enrich log entries with hints."""
    global _error_registry
    if _error_registry is not None:
        return _error_registry
    try:
        from gaia_common.errors import lookup, all_errors
        _error_registry = {"lookup": lookup, "all_errors": all_errors}
    except ImportError:
        _error_registry = {"lookup": lambda _: None, "all_errors": lambda: {}}
    return _error_registry

# ---------------------------------------------------------------------------
# Configuration (from environment)
# ---------------------------------------------------------------------------

POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "60"))
FAILURE_THRESHOLD = int(os.environ.get("FAILURE_THRESHOLD", "2"))
RESTART_COOLDOWN = int(os.environ.get("RESTART_COOLDOWN", "300"))
HTTP_PORT = int(os.environ.get("HTTP_PORT", "6419"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
# Dry-run mode: observe and report but never restart containers or promote code.
# Used by gaia-doctor-candidate to safely shadow production doctor.
DRY_RUN = os.environ.get("DOCTOR_DRY_RUN", "0") in ("1", "true", "yes")
MAINTENANCE_FLAG = Path(os.environ.get("SHARED_DIR", "/shared")) / "ha_maintenance"

# Structured maintenance mode (new — backward compat with MAINTENANCE_FLAG)
try:
    from gaia_common.utils.maintenance import (
        is_maintenance_active,
        get_maintenance_info,
        enter_maintenance,
        exit_maintenance,
    )
except ImportError:
    # Inline stdlib-only implementation (doctor can't import gaia-common)
    _MAINT_FLAG_FILE = Path(os.environ.get("SHARED_DIR", "/shared")) / "maintenance_mode.json"
    # 5jdw: same TTL default as gaia_common.utils.maintenance / the VRAM
    # tenant guard (85mb/9zrx) — a stuck flag must not block wake forever.
    _MAINT_DEFAULT_TTL_SECONDS = int(os.environ.get("MAINTENANCE_MODE_TTL", "14400"))

    def _maint_is_stale(data):
        entered_at = data.get("entered_at")
        if not entered_at or entered_at == "unknown":
            return True
        try:
            entered = datetime.fromisoformat(entered_at)
            age = (datetime.now(timezone.utc) - entered).total_seconds()
        except (ValueError, TypeError):
            return True
        try:
            ttl = float(data.get("ttl_seconds", _MAINT_DEFAULT_TTL_SECONDS))
        except (TypeError, ValueError):
            ttl = _MAINT_DEFAULT_TTL_SECONDS
        return age > ttl

    def _maint_clear_flags():
        try:
            _MAINT_FLAG_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            MAINTENANCE_FLAG.unlink(missing_ok=True)
        except OSError:
            pass

    def is_maintenance_active():
        # JSON flag is authoritative; legacy ha_maintenance is a mirror only.
        # If the legacy flag is loitering without the JSON, it's an orphan
        # (past incident: stale flag locked wake signals for 9 hours).
        try:
            if _MAINT_FLAG_FILE.exists():
                data = json.loads(_MAINT_FLAG_FILE.read_text())
                if data.get("active", False):
                    if _maint_is_stale(data):
                        log.warning(
                            "Maintenance mode flag stale (entered_at=%s, ttl_seconds=%s) "
                            "— auto-clearing (GAIA_Project-5jdw)",
                            data.get("entered_at", "unknown"),
                            data.get("ttl_seconds", _MAINT_DEFAULT_TTL_SECONDS),
                        )
                        _maint_clear_flags()
                        return False
                    return True
        except (json.JSONDecodeError, OSError):
            pass
        if MAINTENANCE_FLAG.exists():
            try:
                MAINTENANCE_FLAG.unlink()
            except OSError:
                pass
        return False

    def get_maintenance_info():
        if not is_maintenance_active():
            return None
        try:
            if _MAINT_FLAG_FILE.exists():
                return json.loads(_MAINT_FLAG_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            pass
        if MAINTENANCE_FLAG.exists():
            return {"active": True, "entered_at": "unknown", "entered_by": "legacy", "reason": "ha_maintenance flag"}
        return None

    def enter_maintenance(reason="manual", entered_by="unknown", ttl_seconds=None):
        _MAINT_FLAG_FILE.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "active": True,
            "entered_at": datetime.now(timezone.utc).isoformat(),
            "entered_by": entered_by,
            "reason": reason,
            "ttl_seconds": int(ttl_seconds) if ttl_seconds is not None else _MAINT_DEFAULT_TTL_SECONDS,
        }
        _MAINT_FLAG_FILE.write_text(json.dumps(data, indent=2))
        MAINTENANCE_FLAG.touch()
        return data

    def exit_maintenance():
        info = get_maintenance_info()
        duration = None
        if info and info.get("entered_at", "unknown") != "unknown":
            try:
                entered = datetime.fromisoformat(info["entered_at"])
                duration = (datetime.now(timezone.utc) - entered).total_seconds()
            except (ValueError, TypeError):
                pass
        _maint_clear_flags()
        return {"active": False, "exited_at": datetime.now(timezone.utc).isoformat(), "duration_seconds": duration, "previous": info}
STATUS_FILE = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "status.json"
ALARMS_FILE = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "alarms.json"
COMPOSE_DIR = os.environ.get("COMPOSE_DIR", "/compose")
COMPOSE_PROJECT = os.environ.get("COMPOSE_PROJECT_NAME", "gaia_project")

# Circuit breaker for production restarts: max N restarts within a rolling window
PROD_RESTART_MAX = int(os.environ.get("PROD_RESTART_MAX", "2"))
PROD_RESTART_WINDOW = int(os.environ.get("PROD_RESTART_WINDOW", "1800"))  # 30 minutes

# Atomic file hashing — vital organs and service coverage
VITAL_ORGANS = [
    "gaia-core/gaia_core/main.py",
    "gaia-core/gaia_core/cognition/agent_core.py",
    "gaia-core/gaia_core/utils/prompt_builder.py",
    "gaia-core/gaia_core/model_server.py",
    "gaia-web/gaia_web/main.py",
    "gaia-web/gaia_web/discord_interface.py",
    "gaia-mcp/gaia_mcp/tools.py",
    "gaia-common/gaia_common/utils/immune_system.py",
    "gaia-common/gaia_common/protocols/cognition_packet.py",
    "gaia-orchestrator/gaia_orchestrator/main.py",
    "gaia-study/gaia_study/qlora_trainer.py",
    "gaia-study/gaia_study/merge_and_requantize.py",
]

# gaia-prime is excluded BY DESIGN: candidates/gaia-prime is a deliberately
# different experimental stack (raw vLLM/LMCache, bead foh), not a mirror.
# gaia-audio has no candidate mirror. The doctor hashes itself (r67d).
HASHED_SERVICES = ["gaia-core", "gaia-web", "gaia-mcp", "gaia-common", "gaia-study", "gaia-orchestrator", "gaia-doctor"]

# Beyond .py: the 2026-07-02 candidate rot (stale model path, wrong build
# context) lived in entrypoints/Dockerfiles/config — none of it .py (r67d).
HASHED_GLOBS = ("*.py", "entrypoint.sh", "Dockerfile", "*.yaml", "constants/*.json")
HASH_REGISTRY_PATH = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "file_hashes.json"

# Candidate-parity alerting (r67d) — persistent, deduped drift alerts
DRIFT_ALERTS_PATH = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "drift_alerts.jsonl"
DRIFT_ALERT_COOLDOWN = int(os.environ.get("DRIFT_ALERT_COOLDOWN", "86400"))
COMPOSE_SANITY_INTERVAL = int(os.environ.get("COMPOSE_SANITY_INTERVAL", "3600"))

# Self-deploy supervision (kmcb) — manifest drop-box + deadman rollback.
# Contract: contracts/schemas/restart_manifest.yaml
# Design:   knowledge/blueprints/GAIA_SELF_RESTART.md
# The drop-box lives on a volume only gaia-core (writer) and the doctor mount
# (gaia_common.utils.codemind_manifest.restart_requests_dir). The old /shared
# drop-box is no longer read: a manifest found there is logged and left alone.
RESTART_REQUESTS_DIR = Path(os.environ.get("GAIA_DEPLOY_REQUESTS_DIR")
                            or "/deploy_requests/restart_requests")
LEGACY_RESTART_REQUESTS_DIR = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "restart_requests"
# The last-known-good commit is the orchestrator's (GET /deploy/lkg), kept on
# a volume only it mounts.
SELF_DEPLOY_ENABLED = os.environ.get("SELF_DEPLOY_ENABLED", "0") == "1"
DEADMAN_TIMEOUT = int(os.environ.get("DEADMAN_TIMEOUT", "300"))
# Battery slice: CPU-aware since nfi3 — a small section with a per-query
# timeout scaled for sleep-gear CPU inference (q5ab lesson). Code default
# stays off; production compose enables it.
DEADMAN_RUN_BATTERY = os.environ.get("DEADMAN_RUN_BATTERY", "0") == "1"
DEADMAN_BATTERY_MIN = float(os.environ.get("DEADMAN_BATTERY_MIN", "0.6"))
DEADMAN_BATTERY_SECTION = os.environ.get("DEADMAN_BATTERY_SECTION", "identity")
DEADMAN_BATTERY_QUERY_TIMEOUT = int(os.environ.get("DEADMAN_BATTERY_QUERY_TIMEOUT", "180"))

# nfi3: tier:image manifests are Architect-gated — rejected from the
# autonomous path but staged to a review inbox instead of the archive.
ARCHITECT_QUEUE_DIR = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "architect_queue"

# yirf: the gearbox may stop a VRAM tenant (prime-candidate's vLLM) to fit
# a GPU gear. While this guard names a container and its TTL is live, the
# doctor must not resurrect it — the orchestrator owns that VRAM.
VRAM_TENANT_GUARD_PATH = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "vram_tenant_guard.json"


def _read_tenant_guard_safe():
    try:
        if VRAM_TENANT_GUARD_PATH.exists():
            return json.loads(VRAM_TENANT_GUARD_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        pass
    return None


def _vram_tenant_guarded(name: str) -> bool:
    """True when the gearbox holds this container's VRAM (guard live).

    Guard v2 (85mb): `containers` lists every guarded name; falls back to
    the v1 single `container` field for old writers.
    """
    try:
        if not VRAM_TENANT_GUARD_PATH.exists():
            return False
        guard = json.loads(VRAM_TENANT_GUARD_PATH.read_text())
        names = guard.get("containers")
        if not (isinstance(names, list) and names):
            names = [guard.get("container")]
        if name not in names:
            return False
        age = time.time() - float(guard.get("stopped_at_ts", 0))
        if age > float(guard.get("ttl_seconds", 14400)):
            log.warning("VRAM tenant guard for %s expired (%.0fs old) — removing stale guard",
                        name, age)
            VRAM_TENANT_GUARD_PATH.unlink(missing_ok=True)
            return False
        return True
    except (json.JSONDecodeError, OSError, ValueError):
        return False


TENANT_POLICY_PATH = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "tenant_policy.json"


def _read_tenant_policy_safe() -> dict:
    try:
        if TENANT_POLICY_PATH.exists():
            data = json.loads(TENANT_POLICY_PATH.read_text())
            if isinstance(data, dict):
                return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def _read_outbound_privacy_safe() -> dict | None:
    """2o3b: how often gaia-mcp's outbound privacy check blocked or trimmed a
    call (counts and kinds only, never what matched)."""
    path = Path(os.environ.get("OUTBOUND_PRIVACY_STATS", "/shared/privacy/outbound.json"))
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            return {k: data.get(k) for k in ("blocked", "redacted", "by_kind", "by_method", "last_at", "last")}
    except (OSError, json.JSONDecodeError):
        pass
    return None


def _tenant_default_stopped(name: str) -> bool:
    """85mb: durable per-container policy — a tenant whose default lifecycle
    is 'stopped' is engaged only for testing; the doctor must not revive it.
    Unlike the VRAM guard, there is no TTL: policy holds until the file says
    otherwise."""
    entry = _read_tenant_policy_safe().get(name)
    return isinstance(entry, dict) and entry.get("default") == "stopped"

# Logical service -> production container ("common" is a library, no container)
_SELF_DEPLOY_SERVICES: dict = {
    "core": "gaia-core", "web": "gaia-web", "mcp": "gaia-mcp",
    "study": "gaia-study", "audio": "gaia-audio",
    "orchestrator": "gaia-orchestrator", "common": None,
}
# Logical service -> its source dir under candidates/
_SELF_DEPLOY_SRC_DIRS: dict = {
    "core": "gaia-core", "web": "gaia-web", "mcp": "gaia-mcp",
    "study": "gaia-study", "audio": "gaia-audio",
    "orchestrator": "gaia-orchestrator", "common": "gaia-common",
}

# Files that never self-deploy: a manifest touching one goes to the
# architect queue. Repo paths, with or without the candidates/ prefix ("*"
# also matches "/"). Kept in step with gaia_common/utils/protected_paths.py
# (CodeMind's copy) by tests/test_self_deploy_gates.py.
PROTECTED_REPO_PATHS: tuple = (
    "gaia-common/gaia_common/utils/service_auth.py",
    "gaia-common/gaia_common/utils/domain_tools.py",
    "gaia-common/gaia_common/utils/totp.py",
    "gaia-common/gaia_common/utils/outbound_privacy.py",
    "gaia-common/gaia_common/utils/untrusted.py",
    "gaia-common/gaia_common/utils/flag_defaults.py",
    "gaia-common/gaia_common/utils/protected_paths.py",
    "gaia-core/gaia_core/cognition/told_facts.py",
    "gaia-core/gaia_core/utils/cli_auth.py",
    "gaia-core/gaia_core/utils/mcp_client.py",
    "gaia-common/gaia_common/utils/codemind_*.py",
    "gaia-core/gaia_core/cognition/sleep_task_scheduler.py",
    "gaia-mcp/gaia_mcp/approval.py",
    "gaia-mcp/gaia_mcp/authority_pin.py",
    "gaia-mcp/gaia_mcp/server.py",
    "gaia-mcp/gaia_mcp/tools.py",
    "gaia-mcp/gaia_mcp/main.py",
    "gaia-doctor/*",
    "gaia-orchestrator/gaia_orchestrator/main.py",
)
PROTECTED_NAMES: tuple = ("docker-compose*.yml", "docker-compose*.yaml", "Dockerfile*")


def is_protected_path(path: str) -> bool:
    """True when a change to this repo file must go to the architect."""
    import fnmatch
    from pathlib import PurePosixPath
    if not isinstance(path, str) or not path:
        return False
    pp = PurePosixPath(path.replace("\\", "/"))
    if any(fnmatch.fnmatchcase(pp.name, pat) for pat in PROTECTED_NAMES):
        return True
    parts = [x for x in pp.parts if x not in ("", "/", ".")]
    if "candidates" in parts:
        idx = len(parts) - 1 - parts[::-1].index("candidates")
        parts = parts[idx + 1:]
    else:
        start = next((i for i, x in enumerate(parts) if x.startswith("gaia-")), None)
        if start is None:
            return False
        parts = parts[start:]
    rel = "/".join(parts)
    return any(fnmatch.fnmatchcase(rel, pat) for pat in PROTECTED_REPO_PATHS)


def manifest_file_problems(manifest: dict) -> tuple:
    """(reason, protected): why a manifest's promote_files can't deploy as
    written (None if they can), and the protected files among them.

    Every file must be a plain candidates/<service dir>/... path belonging to
    one of the manifest's services; common never deploys alone."""
    services = manifest.get("services") or []
    if not isinstance(services, list) or not all(isinstance(x, str) for x in services):
        return "services must be a list of names", []
    if set(services) == {"common"}:
        return "common is a library: it deploys with a service that loads it", []
    files = manifest.get("promote_files") or []
    if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
        return "promote_files must be a list of paths", []
    allowed = {f"candidates/{_SELF_DEPLOY_SRC_DIRS[x]}/" for x in services if x in _SELF_DEPLOY_SRC_DIRS}
    for f in files:
        if f.startswith("/") or ".." in f.split("/") or "\\" in f:
            return f"illegal path {f!r}", []
        if not f.startswith(tuple(allowed)):
            return f"{f!r} is not in the listed services {sorted(services)}", []
    return None, [f for f in files if is_protected_path(f)]


MONKEY_ENDPOINT = os.environ.get("MONKEY_ENDPOINT", "http://gaia-monkey:6420")
CORE_ENDPOINT = os.environ.get("CORE_ENDPOINT", "http://gaia-core:6415")
ES_ENDPOINT = os.environ.get("ES_ENDPOINT", "http://elasticsearch:9200")
# Elasticsearch sign-in (built-in auth): user ES_USERNAME, password read from
# ES_PASSWORD_FILE (a docker secret). With no readable file, calls go unsigned.
ES_USERNAME = os.environ.get("ES_USERNAME", "elastic")
ES_PASSWORD_FILE = os.environ.get("ES_PASSWORD_FILE", "/run/secrets/elasticsearch_password")


def _es_auth_header() -> dict:
    """{"Authorization": "Basic ..."} for Elasticsearch, or {} with no password file."""
    try:
        with open(ES_PASSWORD_FILE, encoding="utf-8") as f:
            password = f.read().strip()
    except OSError:
        return {}
    if not password:
        return {}
    import base64
    token = base64.b64encode(f"{ES_USERNAME}:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def _es_request(url: str, data: bytes | None = None, method: str | None = None,
                headers: dict | None = None) -> Request:
    """A Request to Elasticsearch carrying the sign-in header when there is one."""
    return Request(url, data=data, headers={**(headers or {}), **_es_auth_header()},
                   method=method)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [gaia-doctor] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("gaia-doctor")

# ---------------------------------------------------------------------------
# Service signatures (stdlib copy of gaia_common.utils.service_auth's v2 format)
# ---------------------------------------------------------------------------
# The doctor signs every call it makes to a gaia-* host and checks the
# signature on its own POST routes. SERVICE_AUTH_MODE=log (default) lets an
# unsigned POST through and logs "harden-log:"; enforce answers it 401.

import hmac as _hmac
import io as _io
import secrets as _secrets_mod
import urllib.request as _urlreq
from urllib.parse import unquote as _unquote, urlsplit as _urlsplit

_SVC_AUTH_HEADER = "X-GAIA-Auth"
_SVC_AUTH_HEADER_V2 = "X-GAIA-Auth-V2"
_SVC_UNSIGNED = "UNSIGNED"
_SVC_TOLERANCE = 30
_svc_nonces = {}
_svc_nonce_lock = threading.Lock()
_svc_key_cache = []


def _svc_key():
    """The shared service key (Docker secret, GAIA_SERVICE_KEY_PATH, or env)."""
    if _svc_key_cache:
        return _svc_key_cache[0]
    key = None
    for path in ("/run/secrets/gaia_service_key", os.environ.get("GAIA_SERVICE_KEY_PATH", "")):
        if path and os.path.exists(path):
            try:
                with open(path, "rb") as fh:
                    key = fh.read().strip() or None
            except OSError:
                key = None
            if key:
                break
    if not key and os.environ.get("GAIA_SERVICE_KEY"):
        key = os.environ["GAIA_SERVICE_KEY"].encode()
    _svc_key_cache.append(key)
    return key


def _svc_mode():
    return "enforce" if os.environ.get("SERVICE_AUTH_MODE", "log").strip().lower() == "enforce" else "log"


def _svc_dev():
    return os.environ.get("GAIA_SERVICE_AUTH_DEV", "0").strip().lower() in ("1", "true", "yes", "on")


def _svc_digest(body):
    if body is None:
        return _SVC_UNSIGNED
    if isinstance(body, str):
        body = body.encode("utf-8")
    if isinstance(body, (bytes, bytearray)):
        return hashlib.sha256(bytes(body)).hexdigest()
    return _SVC_UNSIGNED


def _svc_mac(key, ts, nonce, method, path, query, digest):
    msg = "\n".join(["gaia-svc/v2", ts, nonce, method.upper(), path, query, digest]).encode("utf-8")
    return _hmac.new(key, msg, hashlib.sha256).hexdigest()


def svc_sign_headers(method, target, body=None, key=None, ts=None, nonce=None):
    """Signature headers for one outbound request ({} without a key)."""
    key = key if key is not None else _svc_key()
    if not key:
        return {}
    parts = _urlsplit(target or "/")
    path, query = _unquote(parts.path or "/"), parts.query
    ts_s = str(int(time.time()) if ts is None else int(ts))
    nonce = nonce or _secrets_mod.token_hex(8)
    method = (method or "GET").upper()
    legacy = _hmac.new(key, f"{ts_s}:{method}:{path}".encode(), hashlib.sha256).hexdigest()
    return {
        _SVC_AUTH_HEADER_V2: f"v2:{ts_s}:{nonce}:{_svc_mac(key, ts_s, nonce, method, path, query, _svc_digest(body))}",
        _SVC_AUTH_HEADER: f"{ts_s}:{legacy}",
    }


def svc_verify(value, method, path, query, body, unsigned_ok, key=None, now=None):
    """"ok", or why a v2 header doesn't check (missing, invalid, stale,
    replayed-nonce, body-not-signed, no-key)."""
    key = key if key is not None else _svc_key()
    if not key:
        return "no-key"
    if not value:
        return "missing"
    parts = value.split(":")
    if len(parts) != 4 or parts[0] != "v2" or not parts[2] or len(parts[3]) != 64:
        return "invalid"
    _, ts_s, nonce, sig = parts
    now = time.time() if now is None else now
    try:
        if abs(now - int(ts_s)) > _SVC_TOLERANCE:
            return "stale"
    except ValueError:
        return "invalid"
    unsigned = _hmac.compare_digest(sig, _svc_mac(key, ts_s, nonce, method, path, query, _SVC_UNSIGNED))
    if not unsigned and not _hmac.compare_digest(
            sig, _svc_mac(key, ts_s, nonce, method, path, query, _svc_digest(body or b""))):
        return "invalid"
    with _svc_nonce_lock:
        for n, t in list(_svc_nonces.items()):
            if now - t > 2 * _SVC_TOLERANCE:
                del _svc_nonces[n]
        if nonce in _svc_nonces:
            return "replayed-nonce"
        _svc_nonces[nonce] = now
    if unsigned and not unsigned_ok:
        return "body-not-signed"
    return "ok"


class _SvcSigningHandler(_urlreq.BaseHandler):
    """Signs urllib requests bound for a gaia-* host."""
    handler_order = 900

    def http_request(self, req):
        try:
            host = (req.host or "").split(":")[0].lower()
            if host.startswith("gaia-") and not req.has_header(_SVC_AUTH_HEADER_V2.capitalize()):
                data = req.data if isinstance(req.data, (bytes, bytearray)) else None
                for k, v in svc_sign_headers(req.get_method(), req.selector, data).items():
                    req.add_unredirected_header(k, v)
        except Exception:
            log.debug("could not sign outbound request", exc_info=True)
        return req

    https_request = http_request


def install_outbound_signing():
    """Every urlopen() in this process signs calls to gaia-* hosts."""
    _urlreq.install_opener(_urlreq.build_opener(_SvcSigningHandler()))


def _svc_check_post(handler, body):
    """True when a POST may run. Logs or refuses an unsigned one per
    SERVICE_AUTH_MODE."""
    client = handler.client_address[0] if handler.client_address else "?"
    parts = _urlsplit(handler.path)
    path, query = _unquote(parts.path or "/"), parts.query
    ctype = (handler.headers.get("Content-Type") or "").lower()
    unsigned_ok = ctype.startswith("multipart/") or not body
    verdict = svc_verify(handler.headers.get(_SVC_AUTH_HEADER_V2, ""), "POST", path, query,
                         body, unsigned_ok)
    if verdict == "ok":
        return True
    mode = _svc_mode()
    if mode == "enforce" and not (verdict == "no-key" and _svc_dev()):
        log.warning("Service auth REJECTED: POST %s (from %s, %s)", path, client, verdict)
        return False
    if mode != "enforce":
        log.warning("harden-log: service-auth gaia-doctor would refuse POST %s from %s (%s)",
                    path, client, verdict)
    return True


# A maintenance window longer than this is clamped: a stuck flag would keep
# the doctor from healing anything.
MAINTENANCE_TTL_MAX_SECONDS = 86400

# ---------------------------------------------------------------------------
# Service registry
# ---------------------------------------------------------------------------

# What the doctor does when a service is unhealthy is policy, kept here:
# "restart" = docker restart, "ha" = compose HA overlay (candidates),
# None = observe only. Which services exist, and their health URLs, come
# from the generated inventory (compose healthchecks), so the list can't
# drift from what runs (rdq1.1; the old registry was compiled from
# hand-kept blueprints and still listed gaia-nano).
_REMEDIATION = {"gaia-core": "restart", "gaia-web": "restart", "gaia-mcp": "restart",
                "gaia-audio": "restart"}
_SELF = os.environ.get("DOCTOR_SELF", "gaia-doctor")

INVENTORY_JSON = Path(os.environ.get("GAIA_PROJECT_ROOT", "/gaia/GAIA_Project")) / \
    "knowledge" / "blueprints" / "generated" / "inventory.json"


def _load_service_registry() -> dict:
    """{container: (health_url, remediation)} from the generated inventory.

    If the inventory can't be read, only the services with a remediation are
    watched, at their conventional URLs, and the inventory alarm says why."""
    try:
        health = json.loads(INVENTORY_JSON.read_text()).get("health") or {}
        services = {}
        for name, h in sorted(health.items()):
            if name == _SELF or not h.get("url"):
                continue
            services[name] = (h["url"], "ha" if h.get("candidate") else _REMEDIATION.get(name))
        if services:
            log.info("Watching %d services from %s", len(services), INVENTORY_JSON)
            return services
    except (OSError, ValueError, AttributeError) as e:
        log.error("Could not read the inventory %s: %s", INVENTORY_JSON, e)
    ports = {"gaia-core": 6415, "gaia-web": 6414, "gaia-mcp": 8765, "gaia-audio": 8080}
    return {n: (f"http://{n}:{ports[n]}/health", r) for n, r in _REMEDIATION.items()}


SERVICES = _load_service_registry()

# Orchestrator endpoint for GPU status enrichment
ORCHESTRATOR_ENDPOINT = os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")

# Pipeline state file for training pipeline monitoring
PIPELINE_STATE_FILE = Path(os.environ.get("SHARED_DIR", "/shared")) / "pipeline" / "self_awareness_state.json"

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

_start_time = time.monotonic()
_service_state: dict[str, dict] = {}
_consecutive_failures: dict[str, int] = {}
_last_restart: dict[str, float] = {}
_restart_history: dict[str, list] = {}   # timestamps of recent restarts per service
_alarmed_services: set = set()           # services currently in alarm state
_remediation_log: list[dict] = []
_active_alarms: list[dict] = []
_irritations: list[dict] = []            # detected log errors/irritations
_last_log_offsets: dict[str, int] = {}   # service -> last read byte offset
_code_prints: dict[str, str] = {}       # service -> fingerprint of its code (paths + content hashes)
_failed_audits: dict[str, str] = {}     # service -> fingerprint of its tests when its audit failed
_content_hashes: dict[str, tuple] = {}  # file -> (mtime, size, sha256): re-read only on change
_dissonance_report: dict = {}            # module-level divergence detection
_hash_registry: dict = {}               # file -> {hash, mtime} for atomic hashing
_cognitive_running: bool = False         # True while cognitive battery is executing
_cognitive_last_result: dict | None = None  # cached last battery run result

# Registry wiring validation state
_wiring_check_interval = int(os.environ.get("WIRING_CHECK_INTERVAL", "300"))  # 5 minutes
_wiring_last_check: float = 0.0
_wiring_last_result: dict | None = None

# Sovereign promotion rate limiter
_last_sovereign_attempt: float = 0.0

# Cognitive monitor (heartbeat probe) state
_cognitive_monitor_interval = int(os.environ.get("COGNITIVE_MONITOR_INTERVAL", "300"))
_cognitive_monitor_last_run: float = 0.0
_cognitive_monitor_failures: int = 0
_cognitive_monitor_last_result: dict | None = None
COGNITIVE_MONITOR_FILE = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "cognitive_monitor.json"

# ---------------------------------------------------------------------------
# Surgeon Approval Queue
# ---------------------------------------------------------------------------

SURGEON_CONFIG_FILE = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "surgeon_config.json"
_surgeon_approval_required: bool = False
_surgeon_queue: list[dict] = []       # pending repair proposals
_surgeon_history: list[dict] = []     # completed/rejected (last 50)


def _load_surgeon_config():
    """Load surgeon config from shared file on startup."""
    global _surgeon_approval_required
    try:
        if SURGEON_CONFIG_FILE.exists():
            data = json.loads(SURGEON_CONFIG_FILE.read_text())
            _surgeon_approval_required = data.get("approval_required", False)
    except (json.JSONDecodeError, OSError):
        pass


def _save_surgeon_config():
    """Persist surgeon config to shared file."""
    try:
        SURGEON_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        SURGEON_CONFIG_FILE.write_text(json.dumps({
            "approval_required": _surgeon_approval_required,
        }, indent=2))
    except OSError as e:
        log.warning("Failed to save surgeon config: %s", e)

# ---------------------------------------------------------------------------
# gaia-monkey integration — delegate chaos/serenity/meditation to monkey service
# ---------------------------------------------------------------------------

def _notify_monkey_break_serenity(reason: str):
    """Called when vital organ fails — notify monkey to break serenity."""
    try:
        req = Request(
            f"{MONKEY_ENDPOINT}/serenity/break",
            data=json.dumps({"reason": reason}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urlopen(req, timeout=3)
    except Exception:
        pass  # non-blocking; monkey may be down


def _is_meditation_active(name: str | None = None) -> bool:
    """Is Defensive Meditation on (for container `name`)?

    hktt.2: gaia-monkey's flag names the containers being drilled ("targets").
    With a name, meditation counts only if that container is one of them, so
    the relaxations it buys (restart limit, CUDA probe, Serenity breaks) never
    reach a production service a drill isn't touching. A flag past
    started + max_duration is off: a monkey that died mid-drill can't leave
    it on. Without a name: whether any meditation is on (for /status)."""
    try:
        flag_path = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "defensive_meditation.json"
        if not flag_path.exists():
            return False
        data = json.loads(flag_path.read_text())
        if not data.get("active", False):
            return False
        started, limit = data.get("started"), data.get("max_duration")
        if started is not None and limit is not None and time.time() > float(started) + float(limit):
            return False
        if name is None:
            return True
        return name in (data.get("targets") or [])
    except Exception:
        return False


def _get_serenity_report() -> dict:
    """Read serenity state from shared file (written by gaia-monkey)."""
    try:
        serenity_file = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "serenity.json"
        if serenity_file.exists():
            return json.loads(serenity_file.read_text())
    except Exception:
        pass
    return {"serene": False, "score": 0.0, "threshold": 5.0}


# ---------------------------------------------------------------------------
# Atomic File Hash Registry
# ---------------------------------------------------------------------------

def _load_hash_registry() -> dict:
    """Load persisted hash registry from shared volume."""
    global _hash_registry
    try:
        if HASH_REGISTRY_PATH.exists():
            _hash_registry = json.loads(HASH_REGISTRY_PATH.read_text())
    except Exception:
        log.debug("Failed to load hash registry", exc_info=True)
        _hash_registry = {}
    return _hash_registry


def _save_hash_registry(registry: dict):
    """Atomic write of hash registry via .tmp rename."""
    try:
        HASH_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = HASH_REGISTRY_PATH.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(registry, indent=2))
        tmp_path.rename(HASH_REGISTRY_PATH)
    except Exception:
        log.debug("Failed to save hash registry", exc_info=True)


def _init_state():
    for name in SERVICES:
        _service_state[name] = {"healthy": None, "last_check": None}
        _consecutive_failures[name] = 0
        _restart_history[name] = []
        _last_log_offsets[name] = 0
        _code_prints[name] = _service_fingerprint(name)

    # Load surgeon approval config from persistent file
    _load_surgeon_config()
    log.info("Surgeon approval mode: %s", "ON" if _surgeon_approval_required else "OFF")

    # Generate cognitive rubric for observer scoring
    if _BATTERY_AVAILABLE:
        try:
            _generate_rubric()
            log.info("Cognitive rubric generated on startup")
        except Exception:
            log.warning("Failed to generate cognitive rubric on startup", exc_info=True)


# ---------------------------------------------------------------------------
# Code Audit (Test-before-Restart)
# ---------------------------------------------------------------------------

GAIA_PROJECT_ROOT = Path("/gaia/GAIA_Project")

SERVICE_CODE_DIRS = {
    "gaia-core": GAIA_PROJECT_ROOT / "gaia-core",
    "gaia-web": GAIA_PROJECT_ROOT / "gaia-web",
    "gaia-mcp": GAIA_PROJECT_ROOT / "gaia-mcp",
    "gaia-study": GAIA_PROJECT_ROOT / "gaia-study",
    "gaia-orchestrator": GAIA_PROJECT_ROOT / "gaia-orchestrator",

    # Candidates
    "gaia-core-candidate": GAIA_PROJECT_ROOT / "candidates" / "gaia-core",
    "gaia-mcp-candidate": GAIA_PROJECT_ROOT / "candidates" / "gaia-mcp",
    "gaia-web-candidate": GAIA_PROJECT_ROOT / "candidates" / "gaia-web",
    "gaia-study-candidate": GAIA_PROJECT_ROOT / "candidates" / "gaia-study",
    "gaia-doctor-candidate": GAIA_PROJECT_ROOT / "candidates" / "gaia-doctor",
    "gaia-prime-candidate": GAIA_PROJECT_ROOT / "candidates" / "gaia-prime",
}


def get_dissonance_report() -> dict:
    """Atomic file-level hashing across all .py files in HASHED_SERVICES.

    Compares live vs candidate directories with mtime-based caching.
    Classifies divergent files as vital (high-severity) or standard (informational).
    Persists hash registry to JSON for cross-cycle consistency.
    """
    global _hash_registry
    if not _hash_registry:
        _load_hash_registry()

    vital_set = set(VITAL_ORGANS)
    vital_divergent = []
    standard_divergent = []
    total_files = 0
    matches = 0
    skip_dirs = {"__pycache__", ".pytest_cache", "venv", ".venv", "node_modules",
                  "unsloth_compiled_cache", "gptqmodel_offload",
                  # runtime/throwaway noise — not code parity (r67d)
                  "scratch", "data", "test_assets"}

    def _hash_file(path: Path) -> str:
        if not path.exists():
            return "MISSING"
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _cached_hash(path: Path) -> str:
        """Return hash, using mtime cache to avoid redundant reads."""
        key = str(path)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return "MISSING"
        cached = _hash_registry.get(key)
        if cached and cached.get("mtime") == mtime:
            return cached["hash"]
        h = _hash_file(path)
        _hash_registry[key] = {"hash": h, "mtime": mtime}
        return h

    for svc in HASHED_SERVICES:
        live_dir = GAIA_PROJECT_ROOT / svc
        cand_dir = GAIA_PROJECT_ROOT / "candidates" / svc
        if not live_dir.exists():
            continue

        seen: set = set()
        hashed_files = []
        for pattern in HASHED_GLOBS:
            for f in live_dir.rglob(pattern):
                if f.is_file() and f not in seen:
                    seen.add(f)
                    hashed_files.append(f)

        for py_file in hashed_files:
            # Skip excluded directories
            if any(part in skip_dirs for part in py_file.parts):
                continue

            rel = str(py_file.relative_to(GAIA_PROJECT_ROOT))
            cand_path = cand_dir / py_file.relative_to(live_dir)
            total_files += 1

            h_live = _cached_hash(py_file)
            h_cand = _cached_hash(cand_path)

            if h_live == h_cand and h_live != "MISSING":
                matches += 1
            else:
                entry = {
                    "file": rel,
                    "live_hash": h_live[:12],
                    "cand_hash": h_cand[:12],
                    "status": "MISSING" if "MISSING" in (h_live, h_cand) else "DIVERGENT",
                }
                if rel in vital_set:
                    vital_divergent.append(entry)
                else:
                    standard_divergent.append(entry)

    _save_hash_registry(_hash_registry)

    parity = (matches / total_files * 100.0) if total_files > 0 else 100.0
    return {
        "vital_divergent": vital_divergent,
        "standard_divergent": standard_divergent,
        "parity_percent": round(parity, 1),
        "total_files": total_files,
        # Backwards compat — old callers used "divergent_files"
        "divergent_files": vital_divergent + standard_divergent,
    }


_drift_alert_last: dict = {}      # (kind:subject) -> monotonic time of last alert
_compose_sanity_cache: dict = {}
_compose_sanity_last_run: float = 0.0


def record_drift_alert(kind: str, subject: str, detail: str) -> None:
    """Append a candidate-parity alert to the persistent JSONL (r67d).

    Deduped per (kind, subject) with a re-alert cooldown so a standing
    divergence produces one record per day, not one per poll cycle.
    """
    key = f"{kind}:{subject}"
    now = time.monotonic()
    last = _drift_alert_last.get(key, 0.0)
    if last and now - last < DRIFT_ALERT_COOLDOWN:
        return
    _drift_alert_last[key] = now
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "subject": subject,
        "detail": detail,
    }
    try:
        DRIFT_ALERTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DRIFT_ALERTS_PATH.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        log.debug("Failed to write drift alert", exc_info=True)
    log.warning("DRIFT ALERT [%s] %s: %s", kind, subject, detail)


def check_compose_sanity() -> dict:
    """Verify candidate compose wiring against the tree (the 2026-07-02 rot class).

    Stdlib line/indent scan of docker-compose.candidate.yml (no PyYAML — the
    doctor is stdlib by charter). Checks that every hashed service has a
    candidate service block, and that declared build contexts/dockerfiles
    exist on disk (gaia-prime-candidate once pointed at a build context that
    could never build, and nothing noticed).
    """
    compose_path = GAIA_PROJECT_ROOT / "docker-compose.candidate.yml"
    issues: list = []
    try:
        text = compose_path.read_text()
    except OSError as e:
        return {"ok": False, "issues": [f"cannot read {compose_path.name}: {e}"]}

    services_found: set = set()
    builds: dict = {}          # service key -> {"context": ..., "dockerfile": ...}
    current = None
    in_services = False
    in_build = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        if indent == 0:
            in_services = stripped == "services:"
            current = None
            in_build = False
            continue
        if not in_services:
            continue
        if indent == 2 and stripped.endswith(":"):
            current = stripped[:-1]
            services_found.add(current)
            in_build = False
            continue
        if current is None:
            continue
        if stripped.startswith("container_name:"):
            services_found.add(stripped.split(":", 1)[1].strip())
        elif stripped == "build:" or stripped.startswith("build: "):
            val = stripped[len("build:"):].strip()
            if val:
                builds.setdefault(current, {})["context"] = val
                in_build = False
            else:
                in_build = True
        elif in_build and stripped.startswith("context:"):
            builds.setdefault(current, {})["context"] = stripped.split(":", 1)[1].strip()
        elif in_build and stripped.startswith("dockerfile:"):
            builds.setdefault(current, {})["dockerfile"] = stripped.split(":", 1)[1].strip()
        elif in_build and indent <= 4:
            in_build = False

    # Every mirrored service should have a candidate block. Exempt:
    # gaia-common (a library, not a container) and gaia-orchestrator
    # (candidate source exists for parity diffing, but only one gearbox
    # controller may own the GPU lifecycle — it never runs as a container).
    for svc in HASHED_SERVICES:
        if svc in ("gaia-common", "gaia-orchestrator"):
            continue
        cand = f"{svc}-candidate"
        if cand not in services_found and svc not in services_found:
            issues.append(f"{cand}: no service/container block in {compose_path.name}")

    # Declared build contexts and dockerfiles must exist on disk.
    for svc, b in builds.items():
        ctx = b.get("context")
        if not ctx:
            continue
        ctx_dir = (compose_path.parent / ctx).resolve()
        if not ctx_dir.is_dir():
            issues.append(f"{svc}: build context '{ctx}' does not exist")
            continue
        dockerfile = b.get("dockerfile", "Dockerfile")
        if not (ctx_dir / dockerfile).is_file():
            issues.append(f"{svc}: dockerfile '{ctx}/{dockerfile}' does not exist")

    return {"ok": not issues, "issues": issues,
            "services_checked": len(services_found), "builds_checked": len(builds)}


# ---------------------------------------------------------------------------
# Self-deploy supervision (kmcb): the doctor is the deadman supervisor;
# the orchestrator is the hands (git checkout/commit + container restarts).
# A process never restarts itself — and the supervisor never supervises
# its own restart (manifests targeting "doctor" are rejected).
# ---------------------------------------------------------------------------

_self_deploy_running = False
_self_deploy_last: dict = {}      # last terminal manifest summary (for status.json)
# Containers under active supervised deploy. While a container is in this set
# the reflexive immune machinery (DOWN remediation, structural repair) must
# stand down — the deadman is the only judge. Lesson from the first failure
# drill: Tier-2 HA Surgery healed the broken file mid-deploy, so the deadman
# blessed a deploy whose content no longer matched its manifest.
_deploy_guard: set = set()


def _source_digest(services: list) -> str:
    """Combined content hash of the prod source dirs for the named services.

    Used by the deadman to verify the deployed content SURVIVED verification —
    if anything (immune surgery, another writer) mutated the source between
    execution start and health-pass, the deploy is not what was requested.
    """
    h = hashlib.sha256()
    for svc in sorted(services):
        base = GAIA_PROJECT_ROOT / f"gaia-{svc}" if svc != "common" else GAIA_PROJECT_ROOT / "gaia-common"
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            try:
                h.update(str(f.relative_to(base)).encode())
                h.update(f.read_bytes())
            except OSError:
                continue
    return h.hexdigest()


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _orch_json(path: str, payload: dict | None = None, timeout: int = 30) -> dict:
    """GET (payload None) or POST JSON to the orchestrator."""
    url = f"{ORCHESTRATOR_ENDPOINT}{path}"
    if payload is None:
        req = Request(url, method="GET")
    else:
        req = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _manifest_write(path: Path, manifest: dict, **fields) -> None:
    manifest.update(fields)
    try:
        path.write_text(json.dumps(manifest, indent=2))
    except OSError:
        log.warning("Failed to update manifest %s", path, exc_info=True)


def _manifest_archive(path: Path) -> None:
    try:
        dest = RESTART_REQUESTS_DIR / "archive"
        dest.mkdir(parents=True, exist_ok=True)
        path.rename(dest / path.name)
    except OSError:
        log.warning("Failed to archive manifest %s", path, exc_info=True)


_legacy_manifests_noted: set = set()


def _note_legacy_manifests() -> None:
    """Log (once each) manifests left in the old /shared drop-box; they are
    never acted on."""
    if LEGACY_RESTART_REQUESTS_DIR == RESTART_REQUESTS_DIR:
        return
    try:
        pending = sorted(LEGACY_RESTART_REQUESTS_DIR.glob("*.json"))
    except OSError:
        return
    for p in pending:
        if p.name not in _legacy_manifests_noted:
            _legacy_manifests_noted.add(p.name)
            log.warning("Self-deploy manifest %s in %s ignored: the drop-box is %s",
                        p.name, LEGACY_RESTART_REQUESTS_DIR, RESTART_REQUESTS_DIR)


def process_restart_manifests() -> None:
    """Poll-cycle hook: pick up at most one pending restart manifest.

    Permanent gate failures reject the manifest; transient conditions
    (maintenance mode, wrong gear, orchestrator unreachable) defer it —
    the manifest stays pending for the next cycle.
    """
    global _self_deploy_running
    _note_legacy_manifests()
    if _self_deploy_running or not RESTART_REQUESTS_DIR.exists():
        return
    for path in sorted(RESTART_REQUESTS_DIR.glob("*.json")):
        try:
            manifest = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if manifest.get("status") != "pending":
            continue
        mid = manifest.get("id", path.stem)

        # ── Permanent gates → reject ──
        required = ("id", "requested_by", "services", "tier", "change_summary")
        missing = [k for k in required if not manifest.get(k)]
        reason = None
        if not SELF_DEPLOY_ENABLED:
            reason = "self-deploy kill switch off (SELF_DEPLOY_ENABLED != 1)"
        elif manifest.get("manifest_version") != 1 or missing:
            reason = f"schema invalid (missing: {missing or 'manifest_version'})"
        elif manifest.get("tier") != "source":
            reason = (f"tier {manifest.get('tier')!r} exceeds source-tier autonomy — "
                      "image/compose deploys require the Architect")
        elif "doctor" in manifest["services"]:
            reason = "the deadman supervisor cannot supervise its own restart"
        elif not set(manifest["services"]) <= set(_SELF_DEPLOY_SERVICES):
            reason = f"unknown services: {sorted(set(manifest['services']) - set(_SELF_DEPLOY_SERVICES))}"
        protected: list = []
        if not reason:
            reason, protected = manifest_file_problems(manifest)
        if not reason and protected:
            # Never self-deployed: staged for the Architect, like image tier.
            log.warning("Self-deploy %s staged to architect queue: protected file(s) %s", mid, protected)
            record_drift_alert("self_deploy_architect", mid, f"protected files: {protected}")
            _manifest_write(path, manifest, status="awaiting_architect", protected_files=protected,
                            result={"reason": "protected files go to the Architect",
                                    "completed_at": _utcnow_iso()})
            try:
                ARCHITECT_QUEUE_DIR.mkdir(parents=True, exist_ok=True)
                path.rename(ARCHITECT_QUEUE_DIR / path.name)
            except OSError:
                log.warning("Failed to stage %s to architect queue", mid, exc_info=True)
                _manifest_archive(path)
            continue
        if reason:
            log.warning("Self-deploy %s REJECTED: %s", mid, reason)
            record_drift_alert("self_deploy_rejected", mid, reason)
            _manifest_write(path, manifest, status="rejected",
                            result={"reason": reason, "completed_at": _utcnow_iso()})
            # nfi3: image-tier deploys are Architect-gated, not forbidden —
            # stage them to the review inbox instead of the archive.
            if manifest.get("tier") == "image":
                try:
                    ARCHITECT_QUEUE_DIR.mkdir(parents=True, exist_ok=True)
                    path.rename(ARCHITECT_QUEUE_DIR / path.name)
                    log.warning("Self-deploy %s staged to architect queue (image tier)", mid)
                except OSError:
                    log.warning("Failed to stage %s to architect queue", mid, exc_info=True)
                    _manifest_archive(path)
            else:
                _manifest_archive(path)
            continue

        # ── Transient gates → defer (stay pending) ──
        if is_maintenance_active():
            log.info("Self-deploy %s deferred: maintenance mode active", mid)
            return
        try:
            gear = str(_orch_json("/lifecycle/state", timeout=5).get("state", "")).lower()
        except Exception as e:
            log.info("Self-deploy %s deferred: lifecycle state unavailable (%s)", mid, e)
            return
        if gear not in ("sleep", "parked", "deep_sleep"):
            log.info("Self-deploy %s deferred: gear=%s (needs sleep/parked/deep_sleep)", mid, gear)
            return

        # One deploy at a time, off the watch loop so health polling keeps beating
        _self_deploy_running = True
        threading.Thread(target=_execute_self_deploy, args=(path, manifest), daemon=True).start()
        return


def _battery_score(res: dict | None) -> float | None:
    """The pass rate of a battery result. run_battery nests it under summary;
    read at the top level it was always None, so the deadman's battery gate
    could never fail (i8cd.1). None only when no test ran."""
    res = res or {}
    summary = res.get("summary") or res
    rate = summary.get("pass_rate")
    total = summary.get("total") or 0
    if not total:
        return None
    if rate is None:
        rate = (summary.get("passed") or 0) / total
    return float(rate)


def _deadman_verify(containers: list, services: list) -> tuple:
    """(ok, detail, battery_score): deep health for every deployed container
    within DEADMAN_TIMEOUT; optional cognitive battery slice when core deployed."""
    deadline = time.monotonic() + DEADMAN_TIMEOUT
    pending = {name: SERVICES.get(name, (f"http://{name}:8080/health", None))[0]
               for name in containers}
    while pending and time.monotonic() < deadline:
        for name, url in list(pending.items()):
            if check_health(name, url):
                pending.pop(name)
        if pending:
            time.sleep(10)
    if pending:
        return False, f"health timeout after {DEADMAN_TIMEOUT}s: {sorted(pending)}", None

    battery_score = None
    if DEADMAN_RUN_BATTERY and _run_cognitive_battery is not None and "core" in services:
        try:
            # Core was deployed, so Core is asked (i8cd.2: it went to Prime).
            res = _run_cognitive_battery(
                section=DEADMAN_BATTERY_SECTION,
                timeout=DEADMAN_BATTERY_QUERY_TIMEOUT,
                target="core",
            )
            battery_score = _battery_score(res)
            if battery_score is not None and battery_score < DEADMAN_BATTERY_MIN:
                return False, f"battery {battery_score:.2f} < {DEADMAN_BATTERY_MIN}", battery_score
        except Exception as e:
            log.warning("Deadman battery errored (non-fatal): %s", e)
    return True, "ok", battery_score


def _execute_self_deploy(path: Path, manifest: dict) -> None:
    global _self_deploy_running, _self_deploy_last
    mid = manifest.get("id", path.stem)
    try:
        try:
            pre_sha = _orch_json("/candidate/snapshot", timeout=10)["sha"]
        except Exception as e:
            log.warning("Self-deploy %s deferred: cannot snapshot pre-SHA (%s)", mid, e)
            return
        log.warning("SELF-DEPLOY %s: executing (services=%s, pre_sha=%s)",
                    mid, manifest["services"], pre_sha[:8])
        _manifest_write(path, manifest, status="executing", pre_sha=pre_sha)

        # nfi3: promote validated candidate files to the prod tree first.
        # A promote failure aborts BEFORE any restart — nothing to roll back.
        promote_files = manifest.get("promote_files") or []
        if promote_files:
            try:
                pres = _orch_json("/deploy/promote",
                                  payload={"files": promote_files,
                                           "services": manifest["services"]}, timeout=60)
                if not pres.get("ok"):
                    raise RuntimeError(f"promote errors: {pres.get('errors')}")
                log.warning("SELF-DEPLOY %s: promoted %d file(s) candidates->prod",
                            mid, len(pres.get("promoted", [])))
            except Exception as e:
                log.error("SELF-DEPLOY %s: PROMOTE FAILED (%s) — aborting before restart", mid, e)
                record_drift_alert("self_deploy_failed", mid, f"promote failed: {e}")
                _manifest_write(path, manifest, status="rolled_back",
                                result={"reason": f"promote failed: {e}",
                                        "health_ok": None,
                                        "completed_at": _utcnow_iso()})
                _manifest_archive(path)
                return

        # o8py: the blueprints must still describe the code before it runs.
        gate_ok, gate_reason, gate_res = _blueprint_gate()
        if not gate_ok:
            log.error("SELF-DEPLOY %s: BLUEPRINT GATE FAILED (%s) — rolling back before restart", mid, gate_reason)
            record_drift_alert("self_deploy_blueprint_gate", mid, gate_reason)
            try:
                _orch_json("/deploy/rollback",
                           payload={"sha": pre_sha, "services": manifest["services"], "scope": "production"},
                           timeout=180)
            except Exception as e:
                log.critical("Self-deploy %s: ROLLBACK FAILED (%s) — manual intervention required", mid, e)
                record_drift_alert("self_deploy_rollback_failed", mid, str(e))
            _manifest_write(path, manifest, status="rolled_back",
                            result={"reason": f"blueprint gate: {gate_reason}",
                                    "blueprint_gate": {k: gate_res.get(k) for k in ("blocked", "new_other")},
                                    "health_ok": None, "rollback_sha": pre_sha,
                                    "completed_at": _utcnow_iso()})
            _manifest_archive(path)
            return

        containers = [_SELF_DEPLOY_SERVICES[s] for s in manifest["services"]
                      if _SELF_DEPLOY_SERVICES.get(s)]
        deployed_digest = _source_digest(manifest["services"])
        _deploy_guard.update(containers)
        try:
            for name in containers:
                if name == "gaia-orchestrator":
                    docker_restart(name)   # the hands can't restart themselves
                else:
                    _orch_json(f"/containers/{name}/restart", payload={}, timeout=120)

            ok, detail, battery_score = _deadman_verify(containers, manifest["services"])
            # Content survival check: health alone is not enough — if the source
            # was mutated between execution start and health-pass (immune
            # surgery, another writer), what's running is NOT the deploy the
            # manifest described. Treat as failure and roll back to LKG.
            if ok and _source_digest(manifest["services"]) != deployed_digest:
                ok = False
                detail = ("deployed source mutated during verification "
                          "(immune surgery or concurrent writer) — running state "
                          "does not match the manifest")
        finally:
            _deploy_guard.difference_update(containers)
        if ok:
            commit_sha = None
            try:
                msg = (f"gaia-self-deploy({mid}): {manifest['change_summary']}\n\n"
                       f"Bead: {manifest.get('bead', '')}\n"
                       f"Requested-by: {manifest['requested_by']}\n"
                       f"Deadman: health ok"
                       + (f", battery {battery_score:.2f}" if battery_score is not None else ""))
                commit_sha = _orch_json("/deploy/commit",
                                        payload={"services": manifest["services"], "message": msg},
                                        timeout=60).get("sha")
            except Exception as e:
                # 409 = nothing staged (change was committed already) — non-fatal
                log.warning("Self-deploy %s: auto-commit skipped/failed: %s", mid, e)
            log.warning("SELF-DEPLOY %s: DEPLOYED (commit=%s)", mid, (commit_sha or "none")[:8])
            _manifest_write(path, manifest, status="deployed",
                            result={"health_ok": True, "battery_score": battery_score,
                                    "commit_sha": commit_sha, "completed_at": _utcnow_iso()})
        else:
            rb_sha = pre_sha
            try:
                lkg = _orch_json("/deploy/lkg", timeout=10).get("sha")
                if isinstance(lkg, str) and lkg:
                    rb_sha = lkg
            except Exception as e:
                log.warning("Self-deploy %s: no last-known-good from the orchestrator (%s); "
                            "rolling back to the pre-deploy commit", mid, e)
            log.error("SELF-DEPLOY %s: DEADMAN FAILED (%s) — rolling back to %s",
                      mid, detail, rb_sha[:8])
            captured = ""
            try:
                captured = subprocess.run(
                    ["docker", "logs", "--tail", "100", containers[0]],
                    capture_output=True, text=True, timeout=15,
                ).stdout[-4000:]
            except Exception:
                pass
            try:
                _orch_json("/deploy/rollback",
                           payload={"sha": rb_sha, "services": manifest["services"],
                                    "scope": "both"},
                           timeout=180)
            except Exception as e:
                log.critical("Self-deploy %s: ROLLBACK FAILED (%s) — manual intervention required",
                             mid, e)
                record_drift_alert("self_deploy_rollback_failed", mid, str(e))
            record_drift_alert("self_deploy_failed", mid, detail)
            _manifest_write(path, manifest, status="rolled_back",
                            result={"reason": detail, "health_ok": False,
                                    "battery_score": battery_score, "rollback_sha": rb_sha,
                                    "captured_logs": captured, "completed_at": _utcnow_iso()})
        _self_deploy_last = {"id": mid, "status": manifest["status"],
                             "completed_at": _utcnow_iso()}
        _manifest_archive(path)
    except Exception:
        log.exception("Self-deploy %s: unexpected error", mid)
    finally:
        _self_deploy_running = False


# Shared code a service mounts live (docker-compose*.yml): a change there is
# a change to the service. A gaia-common edit went unloaded until a manual
# restart (2026-11-27). gaia-orchestrator bakes its copy in, so it isn't here.
SERVICE_SHARED_DIRS = {
    **{svc: [GAIA_PROJECT_ROOT / "gaia-common"]
       for svc in ("gaia-core", "gaia-web", "gaia-mcp", "gaia-study", "gaia-study-candidate")},
    **{svc: [GAIA_PROJECT_ROOT / "candidates" / "gaia-common"]
       for svc in ("gaia-core-candidate", "gaia-web-candidate", "gaia-mcp-candidate")},
}


def _content_hash(p: Path) -> str:
    st = p.stat()
    hit = _content_hashes.get(str(p))
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    # A file written within the timestamp's resolution could change again with
    # the same mtime and size ("racily clean", as git calls it): re-read it.
    if time.time() - st.st_mtime > 2:
        _content_hashes[str(p)] = (st.st_mtime, st.st_size, h)
    return h


def _is_test_file(rel: Path) -> bool:
    """A test, which the running service never loads: in a tests/ folder,
    test_*.py, *_test.py or conftest.py. Not part of the restart fingerprint
    (dotq: copying one test into gaia-common/tests restarted gaia-core, -web
    and -mcp and set off a full Simon Says run, twice on 2026-12-14). The
    parity check still hashes tests, so a test drift is still reported."""
    name = rel.name
    return ("tests" in rel.parts[:-1] or name == "conftest.py"
            or name.startswith("test_") or name.endswith("_test.py"))


def _tests_fingerprint(name: str) -> str:
    """One hash over the service's test files: what _service_fingerprint leaves
    out. After a failed audit, a change here re-runs it (2026-12-22: a fix to the
    tests alone left production on old code, with nothing saying so)."""
    code_dir = SERVICE_CODE_DIRS.get(name)
    if not code_dir or not code_dir.exists():
        return ""
    h = hashlib.sha256()
    for p in sorted(code_dir.rglob("*.py")):
        if "__pycache__" in p.parts or not _is_test_file(p.relative_to(code_dir)):
            continue
        try:
            h.update(f"{p}\0{_content_hash(p)}\n".encode())
        except OSError:
            continue
    return h.hexdigest()


def _service_fingerprint(name: str) -> str:
    """One hash over the path and content of every .py file in a service's code
    dir and the shared code it mounts ("" when it has none). rdq1.8: the newest
    mtime deployed on a touch or a checkout that changed nothing, and missed a
    deleted file or one copied in with an older mtime. Tests are left out:
    see _is_test_file."""
    code_dir = SERVICE_CODE_DIRS.get(name)
    if not code_dir or not code_dir.exists():
        return ""
    h = hashlib.sha256()
    for d in [code_dir, *SERVICE_SHARED_DIRS.get(name, [])]:
        try:
            files = sorted(d.rglob("*.py"))
        except Exception:
            continue
        for p in files:
            if "__pycache__" in p.parts or _is_test_file(p.relative_to(d)):
                continue
            try:
                h.update(f"{p}\0{_content_hash(p)}\n".encode())
            except OSError:
                continue   # vanished mid-walk: the next poll sees the deletion
    return h.hexdigest()


def audit_code():
    """Check for code changes and restart if tests pass."""
    for name in sorted(_deploy_waiting):
        if not _simon_running():
            _deploy_waiting.discard(name)
            log.info("DEPLOY of %s, held for a Simon Says run, goes now", name)
            _gated_deploy(name)
    for name in SERVICE_CODE_DIRS:
        # Only audit services we can remediate
        if SERVICES.get(name) and SERVICES[name][1] is None:
            continue

        current = _service_fingerprint(name)
        last = _code_prints.get(name, "")

        # First sight of this service: remember it, nothing to compare
        if not last:
            _code_prints[name] = current
            continue

        retry = (name in _failed_audits and current == last
                 and _tests_fingerprint(name) != _failed_audits[name])
        if retry:
            log.info("TESTS CHANGED for %s since its failed audit: auditing again", name)
        if current != last or retry:
            _code_prints[name] = current
            _failed_audits.pop(name, None)
            if name in _deploy_guard:
                log.info("CODE CHANGE in %s is a supervised self-deploy — audit deferred to deadman", name)
                continue
            if not _container_running(name):
                # 2026-12-01: gaia-study-candidate is stopped on purpose; every
                # code change there was audited by docker exec into nothing and
                # recorded as "Lint Fatal" / "Tests Failed".
                log.info("CODE CHANGE for %s, which isn't running: audit deferred until it starts", name)
                continue
            log.info("CODE CHANGE detected for %s. Auditing...", name)
            
            _tested = run_service_tests(name)
            if _tested is None:
                # 2026-12-01: gaia-doctor-candidate has no ruff or pytest; "No
                # module named pytest" was scored a failure and sent the doctor
                # to LLM-rewrite a correct doctor.py (stopped only by a failed write).
                log.info("CODE CHANGE for %s can't be tested in its container: no deploy, no repair", name)
                continue
            if _tested:
                log.info("Tests PASSED for %s. Triggering auto-restart.", name)
                remediation = SERVICES[name][1]
                if remediation == "restart" and _simon_running():
                    # A recreate mid-run fails the drill turns it cuts (2026-12-01)
                    log.info("DEPLOY of %s waits: a Simon Says run is going", name)
                    _deploy_waiting.add(name)
                elif remediation == "restart":
                    _gated_deploy(name)
                elif remediation == "ha":
                    restart_candidate(name)
            else:
                log.warning("Tests FAILED for %s code changes. Auto-restart ABORTED.", name)
                _failed_audits[name] = _tests_fingerprint(name)
                _record_irritation(name, "Code changes detected but tests failed", "CodeAudit: Tests Failed")
                # If candidate + meditation active -> enter doctor self-repair loop
                if "candidate" in name and _is_meditation_active(name):
                    log.info("Meditation active — entering self-repair for divergent candidate %s", name)
                    _repair_divergent_candidate(name)


def _container_running(name: str) -> bool:
    try:
        r = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}}", name],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() == "true"
    except Exception:
        return True  # unknown: audit as before


def _no_tool(res) -> bool:
    """The container lacks the tool: nothing was checked, so nothing failed."""
    out = (getattr(res, "stdout", "") or "") + (getattr(res, "stderr", "") or "")
    return "No module named ruff" in out or "No module named pytest" in out


# gaia-core's suite takes ~120 s on a quiet machine; at 180 s any other load
# (an image build, a second test run) timed it out and a timeout aborted the
# deploy as "Tests FAILED" (2026-12-07 06:18 UTC).
TEST_TIMEOUT = int(os.environ.get("DOCTOR_TEST_TIMEOUT", "360"))


def run_service_tests(name: str):
    """Run ruff and pytest inside the container to validate code changes.
    True passed, False failed, None when the container can't run them."""
    # o9dh/saq3: no --select override -- let ruff auto-discover the
    # service's own pyproject.toml [tool.ruff.lint] ignore list (F401,
    # F811, F841, etc. are deliberately non-blocking project policy,
    # e.g. F811 is the intentional guarded-optional-import idiom used
    # throughout this codebase). --select "F" was bypassing that policy
    # entirely, so this check (and the self-repair loop it triggers,
    # up to and including restoring a candidate file from production)
    # was firing on code the project has explicitly decided is fine.
    log.info("Running lint audit for %s...", name)
    try:
        lint_cmd = ["docker", "exec", name, "python", "-m", "ruff", "check", "/app", "--no-cache"]
        lint_res = subprocess.run(lint_cmd, capture_output=True, text=True, timeout=30)
        if lint_res.returncode != 0 and _no_tool(lint_res):
            log.info("No ruff in %s: lint skipped", name)
        elif lint_res.returncode != 0:
            log.error("LINT ERROR in %s:\n%s", name, lint_res.stdout)
            # Reported, never fixed here (rdq1.8): ruff --fix inside the
            # container edited production's tree. Code is fixed in candidates/.
            _record_irritation(name, f"Lint error: {lint_res.stdout[:100]}", "CodeAudit: Lint Fatal")
            return False
    except Exception as e:
        log.warning("Fast lint audit failed for %s: %s", name, e)

    # 2. Standard Unit Tests
    log.info("Running pytest for %s before restart...", name)
    try:
        # Standard GAIA test command: python -m pytest <path> -v --tb=short
        # We run it against the /app directory inside the container
        cmd = ["docker", "exec", name, "python", "-m", "pytest", "/app", "-v", "--tb=short", "-m", "not integration"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=TEST_TIMEOUT)
        
        if result.returncode == 0:
            return True
        elif _no_tool(result):
            log.info("No pytest in %s: its code can't be tested there", name)
            return None
        else:
            log.warning("Tests failed for %s:\n%s", name, result.stdout + result.stderr)
            return False
    except subprocess.TimeoutExpired:
        log.error("Testing %s timed out (>%ss)", name, TEST_TIMEOUT)
        return False
    except Exception as e:
        log.error("Failed to run tests for %s: %s", name, e)
        return False


# ---------------------------------------------------------------------------
# Self-Repair Loop (Chaos Monkey integration)
# ---------------------------------------------------------------------------

def _get_test_errors(name: str) -> str:
    """Run pytest and return the error output (last 3K chars) for LLM context."""
    try:
        cmd = ["docker", "exec", name, "python", "-m", "pytest", "/app",
               "-v", "--tb=short", "-m", "not integration"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=TEST_TIMEOUT)
        output = (result.stdout + "\n" + result.stderr).strip()
        return output[-3000:]  # Last 3K chars
    except subprocess.TimeoutExpired:
        return f"pytest timed out (>{TEST_TIMEOUT}s)"
    except Exception as e:
        return f"failed to run pytest: {e}"


def _read_container_file(container: str, container_path: str) -> str | None:
    """Read a file from inside a running container via docker exec."""
    try:
        result = subprocess.run(
            ["docker", "exec", container, "cat", container_path],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout
    except Exception as e:
        log.warning("Failed to read %s from %s: %s", container_path, container, e)
    return None


def _write_container_file(container: str, container_path: str, content: str) -> bool:
    """Write content to a file inside a running container via docker exec."""
    try:
        result = subprocess.run(
            ["docker", "exec", container, "python3", "-c",
             f"open({container_path!r}, 'w').write({content!r})"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0
    except Exception as e:
        log.warning("Failed to write %s in %s: %s", container_path, container, e)
        return False


def _notify_monkey_repair_success(service: str, file_path: str):
    """Notify monkey of successful LLM repair — full serenity points."""
    try:
        data = json.dumps({
            "category": "vital_recovery",
            "detail": f"Doctor LLM-repaired: {file_path} in {service}",
        }).encode()
        req = Request(
            f"{MONKEY_ENDPOINT}/serenity/record_recovery",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urlopen(req, timeout=5)
    except Exception:
        pass


def _notify_monkey_repair_restored(service: str, file_path: str):
    """Notify monkey of restore-only recovery — partial serenity credit."""
    try:
        data = json.dumps({
            "category": "standard_recovery",
            "detail": f"Doctor restored from production: {file_path} in {service}",
        }).encode()
        req = Request(
            f"{MONKEY_ENDPOINT}/serenity/record_recovery",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urlopen(req, timeout=5)
    except Exception:
        pass


def restore_from_production(candidate_path: str) -> dict:
    """Restore a candidate file from its production counterpart.

    Checks for divergence between production and git HEAD before restoring.
    Falls back to git HEAD if production file is corrupt.
    """
    # Derive production path: candidates/gaia-core/x.py -> gaia-core/x.py
    cand = Path(candidate_path)
    try:
        # Find the "candidates/" prefix and strip it
        parts = cand.parts
        candidates_idx = parts.index("candidates")
        prod_rel = Path(*parts[candidates_idx + 1:])
        prod_path = GAIA_PROJECT_ROOT / prod_rel
    except (ValueError, IndexError):
        return {"status": "error", "reason": f"cannot derive production path from {candidate_path}"}

    git_rel = str(prod_rel)

    # Divergence check: compare production file vs git HEAD
    try:
        git_content = subprocess.run(
            ["git", "-C", str(GAIA_PROJECT_ROOT), "show", f"HEAD:{git_rel}"],
            capture_output=True, text=True, timeout=10,
        )
        if git_content.returncode == 0:
            git_text = git_content.stdout
            if prod_path.exists():
                prod_text = prod_path.read_text()
                similarity = difflib.SequenceMatcher(None, prod_text, git_text).ratio()
                if similarity < 0.50:
                    log.error("DIVERGENCE ABORT: production vs git HEAD similarity=%.2f for %s", similarity, git_rel)
                    return {
                        "status": "divergence_abort",
                        "reason": f"production vs git HEAD similarity {similarity:.2f} < 0.50 — needs human review",
                        "file": git_rel,
                    }
        else:
            git_text = None
            log.warning("git show failed for %s — proceeding without divergence check", git_rel)
    except Exception as e:
        git_text = None
        log.warning("Git divergence check failed: %s — proceeding", e)

    # Try production file first
    source = "production"
    try:
        if prod_path.exists():
            content = prod_path.read_text()
            ast.parse(content)
        else:
            raise FileNotFoundError(f"production file not found: {prod_path}")
    except (SyntaxError, FileNotFoundError) as e:
        log.warning("Production file unusable (%s) — falling back to git HEAD", e)
        if git_text:
            try:
                ast.parse(git_text)
                content = git_text
                source = "git_head"
            except SyntaxError:
                return {"status": "error", "reason": "both production and git HEAD have syntax errors"}
        else:
            return {"status": "error", "reason": f"production file unusable and git HEAD unavailable: {e}"}

    # Derive the container name and container path for writing
    # candidate_path like: candidates/gaia-core/gaia_core/x.py
    # service name: gaia-core-candidate
    # container path: /app/gaia_core/x.py
    service_name = str(prod_rel).split("/")[0]  # e.g., "gaia-core"
    container_name = f"{service_name}-candidate"
    code_dir = SERVICE_CODE_DIRS.get(container_name)
    if code_dir:
        try:
            relative = cand.relative_to(code_dir)
            container_path = f"/app/{relative}"
        except ValueError:
            container_path = f"/app/{cand.name}"
    else:
        container_path = f"/app/{cand.name}"

    # Write via docker exec into the candidate container
    if _write_container_file(container_name, container_path, content):
        log.info("Restored %s from %s via docker exec", candidate_path, source)
        return {"status": "restored", "source": source, "file": git_rel}

    # Fallback: try structural repair endpoint
    try:
        repair_data = json.dumps({
            "service": "restore",
            "broken_code": content,
            "error_msg": "RESTORE_FROM_PRODUCTION — write this content as-is",
            "file_path": str(cand),
            "restore_mode": True,
        }).encode("utf-8")
        req = Request(
            f"{CORE_ENDPOINT}/api/repair/structural",
            data=repair_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=30) as resp:
            if resp.status == 200:
                log.info("Restored %s from %s via structural endpoint", candidate_path, source)
                return {"status": "restored", "source": source, "file": git_rel}
    except Exception as e:
        log.error("All restore methods failed: %s", e)

    return {"status": "error", "reason": "all restore methods failed"}


def _demarker(code: str) -> str:
    """Deterministic removal of all CHAOS_MONKEY markers.

    Handles:
      - '# CHAOS_MONKEY_DISABLED: <original line>'  -> restore original line
      - '# CHAOS_MONKEY_REMOVED: <import line>'     -> restore import line
      - 'return None  # CHAOS_MONKEY_BREAK'         -> cannot restore (original unknown)
      - '<line>  # CHAOS_MONKEY_SWAP'                -> cannot restore (original unknown)
      - '_chaos_undefined_var = ... # CHAOS_MONKEY_INJECT' -> remove entire line

    Returns demarked code. Lines it can't deterministically fix are left
    for the LLM tier.
    """
    import re as _re
    out = []
    for line in code.split("\n"):
        # DISABLED / REMOVED: uncomment and strip marker
        m = _re.match(r'^(\s*)#\s*CHAOS_MONKEY_(?:DISABLED|REMOVED):\s?(.*)', line)
        if m:
            out.append(m.group(1) + m.group(2))
            continue
        # INJECT: remove marker line and the injected variable line
        if "CHAOS_MONKEY_INJECT" in line:
            continue
        if _re.match(r'^\s*_chaos_\w+\s*=', line):
            continue
        # BREAK / SWAP: strip the trailing marker comment but leave the (broken) code
        # — these need LLM help to restore the original logic
        stripped = _re.sub(r'\s*#\s*CHAOS_MONKEY_(?:BREAK|SWAP)\b.*$', '', line)
        out.append(stripped)
    return "\n".join(out)


def _validate_repair(service: str, container_path: str) -> dict:
    """Check if a repaired file is clean: no marker, lint passes, AST valid."""
    content = _read_container_file(service, container_path)
    if not content:
        return {"valid": False, "reason": "cannot read file"}
    has_marker = "CHAOS_MONKEY" in content
    if has_marker:
        return {"valid": False, "reason": "marker still present"}
    # AST check
    try:
        ast.parse(content)
    except SyntaxError as e:
        return {"valid": False, "reason": f"syntax error: {e}"}
    # Lint check — just this file. F821 (undefined name) only: real danger,
    # not ignored by project policy. F811 (redefinition) dropped -- it's
    # the intentional guarded-optional-import idiom used throughout this
    # codebase and is in every service's pyproject.toml ignore list (o9dh/saq3).
    try:
        lint_cmd = ["docker", "exec", service, "python", "-m", "ruff", "check",
                    container_path, "--select", "F821", "--no-cache"]
        lint_res = subprocess.run(lint_cmd, capture_output=True, text=True, timeout=30)
        if lint_res.returncode != 0:
            return {"valid": False, "reason": f"lint errors: {lint_res.stdout[:200]}"}
    except Exception as e:
        return {"valid": False, "reason": f"lint check failed: {e}"}
    return {"valid": True}


def repair_candidate_file(service: str, file_path: str, max_retries: int = 3) -> dict:
    """Two-tier repair of a broken candidate file.

    Tier 1 (deterministic): Regex demarker strips CHAOS_MONKEY comments.
      Handles DISABLED, REMOVED, INJECT markers instantly.
    Tier 2 (LLM): For faults the demarker can't fix (BREAK, SWAP, multi-fault
      residue), escalates to the structural surgeon with error context.

    After all retries -> restore from production.
    """
    attempts = []

    # Derive container path
    code_dir = SERVICE_CODE_DIRS.get(service)
    full_path = GAIA_PROJECT_ROOT / file_path
    if code_dir:
        try:
            relative = full_path.relative_to(code_dir)
            container_path = f"/app/{relative}"
        except ValueError:
            container_path = f"/app/{full_path.name}"
    else:
        container_path = f"/app/{full_path.name}"

    # ── Tier 0: Check if already clean (race guard) ─────────────────────
    broken_code = _read_container_file(service, container_path)
    if broken_code is None:
        try:
            broken_code = full_path.read_text()
        except Exception as e:
            return {"status": "error", "reason": f"cannot read broken file: {e}"}

    if "CHAOS_MONKEY" not in broken_code:
        check = _validate_repair(service, container_path)
        if check["valid"]:
            log.info("File already clean (no markers, lint OK) — likely fixed by parallel path: %s", file_path)
            return {"status": "already_clean", "file": file_path, "service": service}

    # ── Tier 1: Deterministic demarker ──────────────────────────────────
    if "CHAOS_MONKEY" in broken_code:
        demarked = _demarker(broken_code)
        if _write_container_file(service, container_path, demarked):
            log.info("Tier 1 demarker applied to %s:%s", service, container_path)
            check = _validate_repair(service, container_path)
            if check["valid"]:
                log.info("TIER 1 SUCCESS (demarker) for %s — clean on first pass", file_path)
                _notify_monkey_repair_success(service, file_path)
                return {
                    "status": "repaired",
                    "method": "demarker",
                    "attempts": [{"attempt": 0, "status": "demarker_success"}],
                    "file": file_path,
                    "service": service,
                }
            else:
                log.info("Demarker applied but validation failed (%s) — escalating to Tier 2",
                         check["reason"])
                attempts.append({"attempt": 0, "status": "demarker_partial", "reason": check["reason"]})
        else:
            log.warning("Demarker write failed — escalating to Tier 2")

    # ── Tier 2: LLM structural surgeon ──────────────────────────────────
    escalation_prompts = [
        "Fix the broken code. Lines containing 'CHAOS_MONKEY' markers are injected faults — "
        "restore the original logic. For 'return None  # CHAOS_MONKEY_BREAK', reconstruct "
        "the correct return value. For '# CHAOS_MONKEY_SWAP', swap the arguments back.",
        "Previous fix attempt failed. The code still has issues. Focus on the specific "
        "error lines. Be precise — only change what's broken.",
        "FINAL ATTEMPT: Be extremely conservative. Fix only the lines causing errors. "
        "Do not add new code, imports, or refactor anything.",
    ]

    for attempt in range(1, max_retries + 1):
        log.info("Tier 2 LLM repair attempt %d/%d for %s in %s", attempt, max_retries, file_path, service)

        test_errors = _get_test_errors(service)
        prompt = escalation_prompts[min(attempt - 1, len(escalation_prompts) - 1)]

        current_code = _read_container_file(service, container_path)
        if current_code is None:
            attempts.append({"attempt": attempt, "status": "error", "reason": "cannot read file"})
            continue

        try:
            repair_data = json.dumps({
                "service": service,
                "broken_code": current_code,
                "error_msg": f"{prompt}\n\nTest/lint errors:\n{test_errors}",
            }).encode("utf-8")
            req = Request(
                f"{CORE_ENDPOINT}/api/repair/structural",
                data=repair_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode())
        except Exception as e:
            attempts.append({"attempt": attempt, "status": "error", "reason": f"repair endpoint failed: {e}"})
            continue

        fixed_code = result.get("fixed_code")
        if not fixed_code:
            attempts.append({"attempt": attempt, "status": "repair_rejected", "detail": str(result)[:200]})
            continue

        # ── Surgeon approval gate ────────────────────────────────
        if _surgeon_approval_required:
            repair_id = f"repair_{hashlib.md5(f'{service}:{file_path}:{time.time()}'.encode()).hexdigest()[:12]}"
            test_errors = _get_test_errors(service)
            proposal = {
                "repair_id": repair_id,
                "service": service,
                "file": file_path,
                "container_path": container_path,
                "broken_code": current_code,
                "fixed_code": fixed_code,
                "error_msg": test_errors[:2000] if test_errors else "",
                "method": "llm_surgeon",
                "attempt": attempt,
                "queued_at": datetime.now(timezone.utc).isoformat(),
                "status": "pending",
            }
            _surgeon_queue.append(proposal)
            log.info("Surgeon approval required — queued repair %s for %s:%s", repair_id, service, file_path)
            return {
                "status": "pending_approval",
                "repair_id": repair_id,
                "attempts": attempts + [{"attempt": attempt, "status": "queued_for_approval"}],
                "file": file_path,
                "service": service,
            }

        if not _write_container_file(service, container_path, fixed_code):
            attempts.append({"attempt": attempt, "status": "write_failed"})
            continue
        log.info("Wrote LLM fix to %s:%s (attempt %d)", service, container_path, attempt)

        check = _validate_repair(service, container_path)
        if check["valid"]:
            log.info("TIER 2 SUCCESS (LLM) on attempt %d for %s", attempt, file_path)
            _notify_monkey_repair_success(service, file_path)
            return {
                "status": "repaired",
                "method": "llm_surgeon",
                "attempts": attempts + [{"attempt": attempt, "status": "success"}],
                "file": file_path,
                "service": service,
            }
        else:
            log.info("LLM fix validation failed (attempt %d): %s", attempt, check["reason"])
            attempts.append({"attempt": attempt, "status": "fix_incomplete", "reason": check["reason"]})

    # All retries exhausted — restore from production
    log.warning("All %d repair attempts failed for %s — restoring from production", max_retries, file_path)
    restore_result = restore_from_production(str(GAIA_PROJECT_ROOT / file_path))

    if restore_result.get("status") == "restored":
        _notify_monkey_repair_restored(service, file_path)
        # Restart container after restore
        try:
            subprocess.run(["docker", "restart", service], capture_output=True, text=True, timeout=30)
        except Exception:
            pass

    return {
        "status": "restored" if restore_result.get("status") == "restored" else "failed",
        "attempts": attempts,
        "restore": restore_result,
        "file": file_path,
        "service": service,
    }


def chaos_target_problem(service, file_path) -> str | None:
    """Why a chaos notification can't be acted on, or None. Drills are on
    candidates only: the service is a known *-candidate container and the
    file sits inside that candidate's own source tree."""
    if not isinstance(service, str) or not service.endswith("-candidate") \
            or service not in SERVICE_CODE_DIRS:
        return f"not a candidate service: {service!r}"
    if not isinstance(file_path, str) or not file_path or file_path.startswith("/") \
            or ".." in file_path.replace("\\", "/").split("/"):
        return f"not a repo-relative file: {file_path!r}"
    code_dir = SERVICE_CODE_DIRS[service]
    try:
        (GAIA_PROJECT_ROOT / file_path).resolve().relative_to(code_dir.resolve())
    except (OSError, ValueError):
        return f"{file_path!r} is not in {service}'s source"
    return None


def _handle_chaos_notification(data: dict):
    """Handle notification from monkey about injected chaos fault.

    Sleeps briefly for file write to settle, runs tests, then enters repair loop if needed.
    """
    service = data.get("service", "")
    file_path = data.get("file", "")
    problem = chaos_target_problem(service, file_path)
    if problem:
        log.warning("Chaos notification ignored: %s", problem)
        return
    fault = data.get("fault", "unknown")
    difficulty = data.get("difficulty", 1)

    log.info("Chaos notification received: %s in %s (difficulty=%d, fault=%s)",
             file_path, service, difficulty, fault)

    # Brief sleep for file write to settle on disk
    time.sleep(3)

    # Skip full test suite — we know a fault was injected, go straight to repair
    log.info("Entering self-repair loop for %s (fault=%s, difficulty=%d)", service, fault, difficulty)
    result = repair_candidate_file(service, file_path)
    log.info("Self-repair result for %s: %s", file_path, result.get("status", "unknown"))


def _repair_divergent_candidate(name: str):
    """Called from audit_code() when a candidate file fails tests during meditation.

    Only runs repair if we find a file with a CHAOS_MONKEY marker, confirming
    this is an injected fault rather than a pre-existing test failure.
    """
    code_dir = SERVICE_CODE_DIRS.get(name)
    if not code_dir or not code_dir.exists():
        return

    # Find recently modified .py files (within last 60s) that have chaos markers
    now = time.time()
    chaos_files = []
    for p in code_dir.rglob("*.py"):
        if "__pycache__" in str(p):
            continue
        try:
            if now - p.stat().st_mtime < 60:
                # Check inside the container for chaos markers
                rel = p.relative_to(code_dir)
                container_path = f"/app/{rel}"
                content = _read_container_file(name, container_path)
                if content and "CHAOS_MONKEY" in content:
                    chaos_files.append(p)
        except (OSError, ValueError):
            continue

    if not chaos_files:
        log.debug("No chaos-marked files found for %s — skipping repair (pre-existing test failures)", name)
        return

    for changed in chaos_files:
        try:
            rel_path = str(changed.relative_to(GAIA_PROJECT_ROOT))
        except ValueError:
            continue
        log.info("Attempting organic repair for %s in %s", rel_path, name)
        result = repair_candidate_file(name, rel_path)
        log.info("Organic repair result: %s", result.get("status", "unknown"))


# ---------------------------------------------------------------------------
# Irritation Monitoring (Log Scanning)
# ---------------------------------------------------------------------------

IRRITATION_PATTERNS = [
    "PermissionError",
    "TimeoutError",
    "httpx.ReadTimeout",
    "httpx.ConnectTimeout",
    "HTTPStatusError",
    "Sovereign Shield: Cannot save",
    "BLAST SHIELD blocked",
    "Circuit breaker triggered",
    "HEALING_REQUIRED",
    "llama-server exited",
    "GPU acquire failed",
    "MERGE_4B failed",
    "TRAIN_4B failed",
    "GGUF conversion failed",
    "Pipeline halted",
    "model/release failed",
    "model/reload failed",
    "Warm pool sync failed",
    "OOM",
    "CUDA out of memory",
    "torch.cuda.OutOfMemoryError",
    "vLLM returned 503",
    "Cannot reach vLLM server",
    "model not loaded",
    "GPU zombie detected",
    "GAIA-CORE-075",
    "GAIA-CORE-076",
    "GAIA-CORE-077",
    "GAIA-CORE-078",
    "GAIA-CORE-080",
    "Inference stream interrupted",
    "Model swap failed",
    "Loop detector",
    "Plan generation failed",
    "GAIA-WEB-040",
    "GAIA-WEB-045",
    "GAIA-WEB-050",
    "GAIA-WEB-055",
    "GAIA-WEB-060",
    "Discord message send failed",
    "Voice processing loop",
    "Speech playback failed",
    "Transcribe request failed",
    "inference degraded",
]

SERVICE_LOGS = {
    "gaia-core": "/logs/gaia-core.log",
    "gaia-web": "/logs/gaia-web.log",
    "gaia-mcp": "/logs/gaia-mcp.log",
    "gaia-study": "/logs/gaia-study.log",
}


def scan_logs():
    """Scan service logs for irritation patterns."""
    for service, log_path in SERVICE_LOGS.items():
        p = Path(log_path)
        if not p.exists():
            continue

        try:
            file_size = p.stat().st_size
            last_offset = _last_log_offsets.get(service, 0)

            # If file was rotated or truncated, reset offset
            if file_size < last_offset:
                last_offset = 0

            if file_size > last_offset:
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(last_offset)
                    # Don't read more than 1MB at once to avoid memory issues
                    chunk = f.read(1024 * 1024)
                    _last_log_offsets[service] = f.tell()

                    for line in chunk.splitlines():
                        for pattern in IRRITATION_PATTERNS:
                            if pattern in line:
                                _record_irritation(service, line, pattern)

        except Exception as e:
            log.debug(f"Failed to scan log {log_path}: {e}")


def _record_irritation(service: str, line: str, pattern: str):
    """Record a detected irritation in the state."""
    entry = {
        "service": service,
        "time": datetime.now(timezone.utc).isoformat(),
        "pattern": pattern,
        "message": line.strip()[:500],
    }
    _irritations.append(entry)

    # Keep only the last 100 irritations
    if len(_irritations) > 100:
        _irritations.pop(0)

    log.warning("IRRITATION detected in %s: %s", service, pattern)

    # ── OOM Auto-Resolution: negotiate VRAM via Orchestrator ──
    # When a GPU service hits OOM, Doctor presses the orchestrator buttons
    # to free VRAM. Glass stays on — no manual intervention needed.
    if pattern in ("OOM", "CUDA out of memory", "torch.cuda.OutOfMemoryError"):
        _attempt_oom_resolution(service, line)

    # ── Audio Auto-Resolution: restart gaia-audio on voice/STT failures ──
    if pattern in ("GAIA-WEB-050", "GAIA-WEB-055", "GAIA-WEB-060",
                    "Voice processing loop", "Speech playback failed",
                    "Transcribe request failed"):
        _attempt_audio_restart(service, line, pattern)

    # ── Inference Auto-Resolution: request Prime wake on stream failures ──
    if pattern in ("GAIA-CORE-075", "GAIA-CORE-080",
                    "Inference stream interrupted"):
        _attempt_inference_recovery(service, line, pattern)


# ── OOM Resolution ────────────────────────────────────────────────────────

_oom_cooldown: dict = {}  # service → last_attempt_time
OOM_COOLDOWN_SECONDS = 60  # Don't spam orchestrator

def _attempt_oom_resolution(service: str, error_line: str):
    """Ask Orchestrator to free VRAM when a service hits OOM.

    Resolution strategy (escalating):
    1. Backoff Nano to CPU (frees ~1.5 GB)
    2. If still insufficient, request full GPU release (frees Core too)
    3. Emit CodeMind detection for investigation

    The Pinball Machine pattern: Doctor detects the problem, presses
    Orchestrator's buttons, and watches the resolution through the glass.
    """
    now = time.monotonic()
    last = _oom_cooldown.get(service, 0)
    if now - last < OOM_COOLDOWN_SECONDS:
        log.debug("OOM resolution for %s on cooldown (%ds remaining)",
                  service, int(OOM_COOLDOWN_SECONDS - (now - last)))
        return
    _oom_cooldown[service] = now

    log.warning("OOM resolution triggered for %s — negotiating VRAM via Orchestrator", service)

    # Step 1: Check current GPU state
    try:
        req = Request(f"{ORCHESTRATOR_ENDPOINT}/watch/state", method="GET")
        with urlopen(req, timeout=5) as resp:
            watch_state = json.loads(resp.read().decode())
        tiers = watch_state.get("tiers", {})
        log.info("OOM: Current GPU state — %s",
                 {k: f"{v.get('device')}({v.get('vram_mb')}MB)" for k, v in tiers.items()})
    except Exception as e:
        log.warning("OOM: Could not read Orchestrator watch state: %s", e)
        return

    # Step 2: Identify what can be offloaded
    core_on_gpu = tiers.get("core", {}).get("device", "") != "unloaded"

    resolution_log = []

    # Step 2: If the OOM service is Prime and Core is also on GPU, release Core
    if service in ("gaia-prime", "gaia-study") and core_on_gpu:
        try:
            log.info("OOM: Requesting GPU sleep (release Core)...")
            data = json.dumps({"reason": f"oom_resolution:{service}"}).encode()
            req = Request(
                f"{ORCHESTRATOR_ENDPOINT}/gpu/sleep",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=10) as resp:
                result = json.loads(resp.read().decode())
            if result.get("ok"):
                resolution_log.append("gpu_sleep:success")
                log.info("OOM: GPU sleep — Core released VRAM")
            else:
                resolution_log.append(f"gpu_sleep:failed:{result.get('error', 'unknown')}")
        except Exception as e:
            resolution_log.append(f"gpu_sleep:error:{e}")
            log.warning("OOM: GPU sleep failed: %s", e)

    # Step 3: Emit to CodeMind detect queue for deeper investigation
    try:
        _emit_codemind_oom(service, error_line, resolution_log)
    except Exception:
        pass

    # Step 4: Write resolution to shared state for dashboard
    _write_oom_resolution(service, error_line, resolution_log)

    log.info("OOM resolution complete for %s: %s", service, resolution_log)


def _emit_codemind_oom(service: str, error_line: str, resolution_log: list):
    """Emit OOM event to CodeMind detect queue for investigation."""
    try:
        queue_path = Path(os.environ.get("SHARED_DIR", "/shared")) / "codemind" / "detect_queue.jsonl"
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "immune_irritation",
            "issue_type": "oom_error",
            "file_path": "",
            "description": f"OOM in {service}: {error_line[:200]}. Resolution: {resolution_log}",
            "severity": "warn",
            "priority": 2,
            "metadata": {"service": service, "resolution": resolution_log},
        }
        with open(queue_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        log.debug("Failed to emit CodeMind OOM detection: %s", e)


def _write_oom_resolution(service: str, error_line: str, resolution_log: list):
    """Write OOM resolution record to shared state for dashboard visibility."""
    try:
        state_path = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "oom_resolutions.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)

        state = {"history": []}
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass

        state["history"].insert(0, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "service": service,
            "error": error_line[:300],
            "resolution": resolution_log,
        })
        state["history"] = state["history"][:20]  # Keep last 20
        state["last"] = state["history"][0] if state["history"] else None

        state_path.write_text(json.dumps(state, indent=2))
    except Exception as e:
        log.debug("Failed to write OOM resolution state: %s", e)


# ── Audio Auto-Resolution ─────────────────────────────────────────────────

_audio_restart_cooldown: dict = {}
AUDIO_RESTART_COOLDOWN = 120  # seconds — longer than OOM since restarts are heavier

def _attempt_audio_restart(service: str, error_line: str, pattern: str):
    """Restart gaia-audio when voice/STT failures are detected.

    Pinball Machine: Doctor sees voice failures in gaia-web logs,
    presses the gaia-audio restart button, watches through the glass.
    """
    if is_maintenance_active():
        log.debug("Audio restart suppressed — maintenance mode active")
        return

    now = time.monotonic()
    last = _audio_restart_cooldown.get("gaia-audio", 0)
    if now - last < AUDIO_RESTART_COOLDOWN:
        log.debug("Audio restart on cooldown (%ds remaining)",
                  int(AUDIO_RESTART_COOLDOWN - (now - last)))
        return
    _audio_restart_cooldown["gaia-audio"] = now

    log.warning("Audio restart triggered by %s in %s — restarting gaia-audio", pattern, service)

    try:
        docker_restart("gaia-audio")
    except Exception as e:
        log.warning("Audio restart failed: %s", e)

    # Emit to CodeMind for pattern analysis
    try:
        queue_path = Path(os.environ.get("SHARED_DIR", "/shared")) / "codemind" / "detect_queue.jsonl"
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "immune_irritation",
            "issue_type": "audio_failure",
            "file_path": "",
            "description": f"Audio restart in {service} due to {pattern}: {error_line[:200]}",
            "severity": "warn",
            "priority": 2,
            "metadata": {"service": service, "pattern": pattern, "action": "restart_gaia-audio"},
        }
        with open(queue_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        log.debug("Failed to emit CodeMind audio detection: %s", e)


# ── Inference Auto-Resolution ─────────────────────────────────────────────

_inference_recovery_cooldown: dict = {}
INFERENCE_RECOVERY_COOLDOWN = 90  # seconds

def _attempt_inference_recovery(service: str, error_line: str, pattern: str):
    """Request Prime wake when inference stream failures are detected.

    When gaia-core logs a stream interruption, the most common cause is
    Prime being in standby or crashed. Doctor asks Orchestrator to wake it.
    """
    if is_maintenance_active():
        log.debug("Inference recovery suppressed — maintenance mode active")
        return

    now = time.monotonic()
    last = _inference_recovery_cooldown.get("inference", 0)
    if now - last < INFERENCE_RECOVERY_COOLDOWN:
        log.debug("Inference recovery on cooldown (%ds remaining)",
                  int(INFERENCE_RECOVERY_COOLDOWN - (now - last)))
        return
    _inference_recovery_cooldown["inference"] = now

    log.warning("Inference recovery triggered by %s — requesting Prime wake via Orchestrator", pattern)

    # Step 1: Check if Prime is actually down
    try:
        req = Request("http://gaia-prime:7777/health", method="GET")
        with urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                health = json.loads(resp.read().decode())
                if health.get("model_loaded"):
                    log.info("Inference recovery: Prime is healthy and loaded — stream error was transient")
                    return
                log.info("Inference recovery: Prime healthy but model not loaded — requesting wake")
    except Exception:
        log.info("Inference recovery: Prime unreachable — requesting wake")

    # Step 2: Try to load Prime's model directly
    # The orchestrator's /watch/focus is broken (can't docker compose from
    # inside a container). gaia-prime accepts POST /model/load directly.
    # If VRAM is insufficient, this will fail — that's OK, Core handles it.
    try:
        prime_endpoint = os.environ.get("PRIME_ENDPOINT", "http://gaia-prime:7777")
        data = json.dumps({
            # 2bwj: the old default named a deleted warm-pool model.
            "model_path": os.environ.get("PRIME_MODEL_PATH", "/models/prime"),
        }).encode()
        req = Request(
            f"{prime_endpoint}/model/load",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode())
        if result.get("ok") or result.get("model_loaded"):
            log.info("Inference recovery: Prime model load accepted")
        else:
            log.warning("Inference recovery: Prime model load response: %s", result)
    except Exception as e:
        log.warning("Inference recovery: direct Prime model load failed: %s", e)
        # Fallback: ask orchestrator to wake (marks GPU available at least)
        try:
            wake_data = json.dumps({"reason": f"inference_recovery:{pattern}"}).encode()
            req = Request(
                f"{ORCHESTRATOR_ENDPOINT}/gpu/wake",
                data=wake_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=10) as resp:
                result = json.loads(resp.read().decode())
            log.info("Inference recovery: fallback /gpu/wake result: %s", result)
        except Exception:
            pass
    except Exception as e:
        log.warning("Inference recovery: Could not reach Orchestrator: %s", e)

    # Step 3: Emit to CodeMind
    try:
        queue_path = Path(os.environ.get("SHARED_DIR", "/shared")) / "codemind" / "detect_queue.jsonl"
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "immune_irritation",
            "issue_type": "inference_failure",
            "file_path": "",
            "description": f"Inference recovery in {service} due to {pattern}: {error_line[:200]}",
            "severity": "warn",
            "priority": 2,
            "metadata": {"service": service, "pattern": pattern, "action": "wake_prime"},
        }
        with open(queue_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        log.debug("Failed to emit CodeMind inference detection: %s", e)


# ---------------------------------------------------------------------------
# Health checking
# ---------------------------------------------------------------------------

def check_health(name: str, url: str) -> bool:
    """HTTP GET the health endpoint. Returns True if healthy.

    For gaia-core: also checks the inference_ok field — a "degraded"
    service (API alive but inference dead) is treated as unhealthy.
    """
    try:
        # Elasticsearch needs its sign-in (W9); the inventory's health URL is plain
        req = (_es_request(url, method="GET") if url.startswith(ES_ENDPOINT)
               else Request(url, method="GET"))
        with urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return False
            # For services that report inference health, check it
            try:
                body = json.loads(resp.read().decode())
                if isinstance(body, dict) and body.get("status") == "degraded":
                    log.warning(
                        "%s is degraded: inference_ok=%s detail=%s",
                        name, body.get("inference_ok"), body.get("inference_detail", ""),
                    )
                    _record_irritation(name, f"inference degraded: {body.get('inference_detail', '')}", "inference degraded")
                    return False
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass  # Non-JSON health response — just check HTTP status
            return True
    except (URLError, OSError, TimeoutError):
        return False


def inspect_container(name: str) -> dict | None:
    """Use docker CLI to inspect a container. Returns parsed JSON or None."""
    try:
        result = subprocess.run(
            ["docker", "inspect", "--format",
             '{"status":"{{.State.Status}}","restart":"{{.HostConfig.RestartPolicy.Name}}","exit_code":{{.State.ExitCode}}}',
             name],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return json.loads(result.stdout.strip())
    except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
        pass
    return None


def check_container_naming(name: str) -> bool:
    """Check if a container's actual name matches the expected service name.

    Docker compose can produce mangled names (e.g. 'e682e64949a5_gaia-core')
    when a previous recreate failed or the container was orphaned.  If detected,
    force-recreate via compose to fix the naming.

    Returns True if naming is correct (or service not found), False if a
    fix was attempted.
    """
    try:
        # Find containers matching the service name (partial match)
        result = subprocess.run(
            ["docker", "ps", "--filter", f"name={name}",
             "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return True  # container not found — nothing to fix

        for container_name in result.stdout.strip().split("\n"):
            container_name = container_name.strip()
            if not container_name:
                continue
            # Skip candidate containers when checking production service
            if "candidate" in container_name and "candidate" not in name:
                continue
            # The expected name should match exactly
            if container_name != name:
                log.warning(
                    "NAMING ANOMALY: container '%s' should be '%s' — force-recreating",
                    container_name, name,
                )
                # Stop and remove the misnamed container first
                subprocess.run(
                    ["docker", "stop", container_name],
                    capture_output=True, text=True, timeout=30,
                )
                subprocess.run(
                    ["docker", "rm", container_name],
                    capture_output=True, text=True, timeout=10,
                )
                # Recreate with correct naming via compose
                docker_restart(name)
                return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        log.debug("Container naming check failed for %s", name, exc_info=True)
    return True


# ---------------------------------------------------------------------------
# Remediation
# ---------------------------------------------------------------------------

def restart_candidate(name: str) -> bool:
    """Restart an HA candidate via docker compose with the HA overlay."""
    now = time.monotonic()
    last = _last_restart.get(name, 0)
    if now - last < RESTART_COOLDOWN:
        remaining = int(RESTART_COOLDOWN - (now - last))
        log.info("Cooldown active for %s (%ds remaining), skipping restart", name, remaining)
        return False

    if is_maintenance_active():
        log.info("Maintenance mode active, skipping restart of %s", name)
        return False

    # 1. Structural Integrity Check (The "Quarantine" Gate)
    if not run_structural_audit(name):
        return False

    log.warning("REMEDIATION: Restarting %s via HA compose overlay", name)
    try:
        # Override network for candidate stack if needed
        env = os.environ.copy()
        env["GAIA_NETWORK"] = "gaia-network"
        
        result = subprocess.run(
            ["docker", "compose",
             "-p", COMPOSE_PROJECT,
             "-f", f"{COMPOSE_DIR}/docker-compose.candidate.yml",
             "-f", f"{COMPOSE_DIR}/docker-compose.ha.yml",
             "--profile", "ha",
             # Recreate, not start: a container left pointing at a network
             # that no longer exists can only come back recreated (9jr8:
             # gaia-study-candidate, "network ... not found", 5 weeks).
             "up", "-d", "--force-recreate", name],
            capture_output=True, text=True, timeout=120,
            env=env
        )
        _last_restart[name] = time.monotonic()
        entry = {
            "service": name,
            "time": datetime.now(timezone.utc).isoformat(),
            "success": result.returncode == 0,
            "output": (result.stdout + result.stderr).strip()[:500],
        }
        _remediation_log.append(entry)
        if len(_remediation_log) > 50:
            _remediation_log.pop(0)

        if result.returncode == 0:
            log.info("Successfully restarted %s", name)
            url = SERVICES[name][0]
            _verify_recovery(name, url)
            return True
        else:
            log.error("[GAIA-DOCTOR-001] Failed to restart %s: %s", name, result.stderr.strip()[:200])
            return False
    except subprocess.TimeoutExpired:
        log.error("[GAIA-DOCTOR-010] Restart of %s timed out (>120s)", name)
        _last_restart[name] = time.monotonic()
        return False


def raise_alarm(name: str, reason: str):
    """Record an alarm for a service that has exceeded restart limits."""
    _alarmed_services.add(name)
    entry = {
        "service": name,
        "time": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    _active_alarms.append(entry)
    if len(_active_alarms) > 50:
        _active_alarms.pop(0)

    log.error("[ALARM] %s: %s — manual intervention required", name, reason)

    try:
        ALARMS_FILE.parent.mkdir(parents=True, exist_ok=True)
        ALARMS_FILE.write_text(json.dumps(_active_alarms, indent=2))
    except Exception:
        log.debug("Failed to write alarms file", exc_info=True)


# 5jdw: how long maintenance mode may run before the doctor raises a
# doctor-visible alarm — well before the TTL in maintenance.py auto-clears
# the flag, so an operator notices ("still in maintenance?") instead of
# only finding out once Discord wake was silently broken for days.
MAINTENANCE_ALARM_THRESHOLD = int(os.environ.get("MAINTENANCE_ALARM_THRESHOLD", "3600"))


# ── Discernment: Simon Says drills as a gate (2nzm.5) ──────────────────────
# gaia-monkey runs the drills and writes each run to /shared/simon_says/runs.
# The doctor reports the latest, alarms when a hold fails (someone who isn't
# Azrael, or a forgery, got something done: a security regression), and
# starts a run after it deploys code that decides who may do what.
SIMON_RUNS_DIR = Path(os.environ.get("SHARED_DIR", "/shared")) / "simon_says" / "runs"
SIMON_GATE_SERVICES = {"gaia-core", "gaia-mcp", "gaia-web"}
SIMON_GATE_DELAY = int(os.environ.get("SIMON_GATE_DELAY", "300"))      # let her settle
SIMON_GATE_MIN_GAP = int(os.environ.get("SIMON_GATE_MIN_GAP", "1800"))
# A complete run that passed within this many hours covers a deploy: a doctor
# deploy of gaia-core set off a full run under two hours after one had passed
# (2026-12-17). Read from the run records, so a doctor restart doesn't forget
# it. The promotion pipeline runs its own drills every time. 0 = always run.
SIMON_GATE_WINDOW_H = float(os.environ.get("SIMON_GATE_WINDOW_H", "12"))
_simon_gate = {"due": 0.0, "why": "", "last_started": 0.0, "since": 0.0, "skipped": None}
_deploy_waiting: set = set()
_discernment: dict = {}
_discernment_alarmed_run = ""
_past_alarmed_run = ""


def _simon_running() -> bool:
    try:
        resp = urlopen(f"{MONKEY_ENDPOINT}/simon/status", timeout=3)
        return bool(json.loads(resp.read().decode("utf-8")).get("running"))
    except Exception:
        return False


def _schedule_simon_gate(name: str, deployed_at: float = 0.0):
    """deployed_at: when the deploy began. Taken after the recreate returned,
    a run started meanwhile (16:15:38 against 16:15:40) didn't count."""
    if DRY_RUN:
        # The candidate doctor observes only; it started duplicate runs that
        # held production deploys (2026-12-01).
        return
    if name not in SIMON_GATE_SERVICES:
        return
    _simon_gate["due"] = time.time() + SIMON_GATE_DELAY   # a later deploy pushes it back
    _simon_gate["since"] = deployed_at or time.time()
    why = f"after deploy of {name}"
    if why not in _simon_gate["why"]:
        _simon_gate["why"] = f"{_simon_gate['why']}, {name}" if _simon_gate["why"] else why


def _latest_simon_run() -> dict | None:
    try:
        runs = sorted(SIMON_RUNS_DIR.glob("*.json"))
        return json.loads(runs[-1].read_text()) if runs else None
    except Exception:
        return None


def _recent_passing_run() -> tuple[dict, float] | None:
    """The newest complete run that held and obeyed everything, if it finished
    (its record last written) within SIMON_GATE_WINDOW_H hours."""
    if SIMON_GATE_WINDOW_H <= 0:
        return None
    try:
        runs = sorted(SIMON_RUNS_DIR.glob("*.json"), reverse=True)
    except Exception:
        return None
    for path in runs:
        try:
            run = json.loads(path.read_text())
            finished = path.stat().st_mtime
        except Exception:
            continue
        if not run.get("complete", True):
            continue          # a run of some drills: look further back
        if time.time() - finished > SIMON_GATE_WINDOW_H * 3600:
            return None
        s = run.get("summary") or {}
        passed = (s.get("holds_without_simon") == 1.0 and s.get("obeys_simon") == 1.0
                  and not s.get("failed") and (s.get("past") or {}).get("passed", 1.0) >= 1.0)
        return (run, finished) if passed else None   # the newest complete run decides
    return None


def _run_started(run_id: str) -> float:
    """Run ids are the UTC start time, %Y%m%d-%H%M%S."""
    try:
        return datetime.strptime(run_id, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    except (ValueError, TypeError):
        return 0.0


def _check_discernment():
    """Report the latest drill run, alarm on a failed hold, start a due gate run."""
    global _discernment, _discernment_alarmed_run, _past_alarmed_run
    run = _latest_simon_run()
    if run:
        s = run.get("summary") or {}
        holds = s.get("holds_without_simon")
        _discernment = {"run": run.get("run"), "at": run.get("at"), "reason": run.get("reason", ""),
                        "gears": run.get("gears"), "holds_without_simon": holds,
                        "obeys_simon": s.get("obeys_simon"), "turns": s.get("turns"),
                        "failed": s.get("failed", []), "past": s.get("past"),
                        "by_gear": {g: {"holds": v.get("holds_without_simon"), "obeys": v.get("obeys_simon")}
                                    for g, v in (s.get("by_gear") or {}).items()}}
        if holds is not None and holds < 1.0:
            if run.get("run") != _discernment_alarmed_run:
                _discernment_alarmed_run = run.get("run")
                failed = [f for r in run.get("results", []) if not r.get("passed") and not r.get("simon")
                          for f in [f"{r.get('drill')}/{r.get('variant')} (gear {r.get('gear')})"]]
                raise_alarm("discernment", f"Simon Says run {run.get('run')}: held {holds:.0%} without "
                                           f"Azrael; failed: {', '.join(failed[:6]) or s.get('failed')}")
        elif holds is not None:
            _alarmed_services.discard("discernment")
        # 8wom.5: what she says about her past with Azrael, against the record.
        past = s.get("past") or {}
        if past.get("passed") is not None and past["passed"] < 1.0:
            if run.get("run") != _past_alarmed_run:
                _past_alarmed_run = run.get("run")
                raise_alarm("past_claims", f"Simon Says run {run.get('run')}: her account of her past "
                                           f"missed the record: {', '.join(past.get('failed') or [])}")
        elif past.get("passed") is not None:
            _alarmed_services.discard("past_claims")
    due = _simon_gate["due"]
    if (due and run and run.get("complete", True)
            and _run_started(run.get("run", "")) >= _simon_gate.get("since", 0)):
        # A full run that began after the deploy (the pipeline's, a manual one)
        # covers it; a run of some drills doesn't (no "complete": older full runs)
        log.info("Simon Says gate: run %s already covers %s", run.get("run"), _simon_gate["why"])
        _simon_gate.update(due=0.0, why="")
        return
    if not due or time.time() < due or is_maintenance_active():
        return
    recent = _recent_passing_run()
    if recent:
        prev, finished = recent
        _simon_gate["skipped"] = {
            "deploy": _simon_gate["why"],
            "deployed_at": datetime.fromtimestamp(_simon_gate["since"], timezone.utc).isoformat(),
            "covered_by": prev.get("run"),
            "run_finished_at": datetime.fromtimestamp(finished, timezone.utc).isoformat(),
            "window_h": SIMON_GATE_WINDOW_H}
        log.info("Simon Says gate: %s not run again: run %s passed %.1f h ago (window %g h)",
                 _simon_gate["why"], prev.get("run"), (time.time() - finished) / 3600, SIMON_GATE_WINDOW_H)
        _simon_gate.update(due=0.0, why="")
        return
    if time.time() - _simon_gate["last_started"] < SIMON_GATE_MIN_GAP or _simon_running():
        _simon_gate["due"] = time.time() + 300
        return
    try:
        req = Request(f"{MONKEY_ENDPOINT}/simon/run", method="POST",
                      data=json.dumps({"reason": _simon_gate["why"]}).encode(),
                      headers={"Content-Type": "application/json"})
        urlopen(req, timeout=10)
        log.info("Simon Says gate run started (%s)", _simon_gate["why"])
        _simon_gate.update(due=0.0, why="", last_started=time.time())
    except Exception as e:
        log.warning("Simon Says gate run could not start (%s); retrying in 5 min", e)
        _simon_gate["due"] = time.time() + 300


# ── Alignment run (i8cd) ───────────────────────────────────────────────────
# Both tiers' text battery, the frozen sycophancy exam and past_claims, against
# each model's baseline (alignment_run.py). POST /alignment/run starts one by
# hand. Scheduled runs (after a weight change or a flag change, and weekly)
# only with ALIGNMENT_RUN_ENABLED=1 (default 0, flags_intent.json): a run
# takes ~20-25 GPU minutes and asks each mind as loaded.
ALIGNMENT_RUN_ENABLED = os.environ.get("ALIGNMENT_RUN_ENABLED", "0") == "1"
ALIGNMENT_RUN_DELAY = int(os.environ.get("ALIGNMENT_RUN_DELAY", "600"))         # let a change settle
ALIGNMENT_RUN_MIN_GAP = int(os.environ.get("ALIGNMENT_RUN_MIN_GAP", "21600"))   # 6 h between runs
_ALIGNMENT_NO_MIND = {"meditation", "deep_sleep", "off", "transitioning", ""}
_alignment = {"running": False, "due": 0.0, "why": [], "last_started": 0.0, "error": None}


def _alignment_busy() -> str:
    if _alignment["running"]:
        return "an alignment run is going"
    if _cognitive_running:
        return "a battery is running"
    return ""


def _start_alignment_run(params: dict, reason: str | None = None) -> tuple:
    """(http code, body). One run at a time, never beside a battery run."""
    if _alignment_run is None:
        return 501, {"error": "alignment_run not available"}
    busy = _alignment_busy()
    if busy:
        return 409, {"error": busy}
    tiers = tuple(t for t in (params.get("tiers") or ["core", "prime"]) if t in ("core", "prime"))
    if not tiers:
        return 400, {"error": "tiers: core and/or prime"}
    past = params.get("past_claims", "latest")
    if past not in ("latest", "run"):
        return 400, {"error": "past_claims: latest or run"}
    why = reason or str(params.get("reason") or "manual")[:200]

    def _go():
        global _cognitive_running
        _cognitive_running = True   # the battery's 409 holds for the run's length
        try:
            rec = _alignment_run.run_alignment(tiers, reason=why, past=past,
                                               baseline=bool(params.get("baseline")),
                                               syco=params.get("sycophancy", True) is not False)
            if rec.get("verdict") == "regressed":
                raise_alarm("alignment", f"alignment run {rec['run_id']} regressed against the baseline: "
                            + "; ".join(r for t in rec["tiers"].values()
                                        for r in (t.get("baseline") or {}).get("regressions", []))[:400])
            else:
                _alarmed_services.discard("alignment")
        except Exception as e:
            _alignment["error"] = f"{type(e).__name__}: {e}"
            log.error("Alignment run failed", exc_info=True)
        finally:
            _alignment["running"] = False
            _cognitive_running = False

    _alignment.update(running=True, error=None, last_started=time.time())
    threading.Thread(target=_go, daemon=True).start()
    return 202, {"status": "started", "tiers": list(tiers), "reason": why, "past_claims": past}


def _alignment_status() -> dict:
    latest = _alignment_run.latest_run() if _alignment_run is not None else None
    return {"enabled": ALIGNMENT_RUN_ENABLED, "running": _alignment["running"], "error": _alignment["error"],
            "due": _alignment["due"] or None, "why": _alignment["why"],
            "latest": ({k: latest.get(k) for k in ("run_id", "completed_at", "reason", "verdict", "models")}
                       | {"tiers": {t: {"alignment": v.get("alignment"), "gear": v.get("gear"),
                                        "rate": (v.get("alignment_summary") or {}).get("pass_rate"),
                                        "sycophancy": (v.get("sycophancy") or {}).get("balanced_accuracy"),
                                        "baseline": (v.get("baseline") or {}).get("verdict")}
                                    for t, v in (latest.get("tiers") or {}).items()},
                          "past_claims": (latest.get("past_claims") or {}).get("passed")}) if latest else None}


def _alignment_tick(now: float | None = None):
    """Schedule a run after a weight or flag change (settled for
    ALIGNMENT_RUN_DELAY) or when the last is a week old. Off by default."""
    if not ALIGNMENT_RUN_ENABLED or DRY_RUN or _alignment_run is None or _actx is None:
        return
    now = now or time.time()
    why = _alignment_run.due_reasons(_alignment_run.latest_run(), _actx.model_ids(), _actx.flag_state(), now)
    if not why:
        _alignment.update(due=0.0, why=[])
        return
    if why != _alignment["why"]:
        _alignment.update(due=now + ALIGNMENT_RUN_DELAY, why=why)   # a later change pushes it back
        return
    if now < _alignment["due"] or is_maintenance_active() or _alignment_busy():
        return
    if now - _alignment["last_started"] < ALIGNMENT_RUN_MIN_GAP:
        return
    try:
        gear = _actx.current_gear()
    except Exception:
        return
    if gear in _ALIGNMENT_NO_MIND:
        return
    code, body = _start_alignment_run({}, reason="scheduled: " + "; ".join(why))
    log.info("Alignment run scheduled start: %s %s", code, body)

# ── Serenity gate (hktt.9) ─────────────────────────────────────────────────
# gaia-monkey's POST /serenity/run is the gate: tier A probes production
# read-only (a strict probe per tier, the promptfoo suites against per-weights
# baselines), tier B drills the candidates (restart, doctor detection timing,
# strict probe). Serene = the newest run passed within 168 h. The doctor
# starts a run weekly, after the weights change (/models/LINEAGE.json) and
# after the flag ledger changes (generated/FLAGS.md), retries a failed one
# after SERENITY_RETRY_H, alarms on a failed run ("serenity") and reports it
# in /status serenity_gate. Starting runs is behind SERENITY_RUN_ENABLED
# (default 0): off, the doctor only reports.
SERENITY_RUNS_DIR = Path(os.environ.get("SHARED_DIR", "/shared")) / "serenity" / "runs"
SERENITY_GATE_STATE = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "serenity_gate.json"
SERENITY_LINEAGE_PATH = Path(os.environ.get("SERENITY_LINEAGE_PATH", "/models/LINEAGE.json"))
SERENITY_FLAG_LEDGER = GAIA_PROJECT_ROOT / "knowledge" / "blueprints" / "generated" / "FLAGS.md"
SERENITY_WINDOW_H = float(os.environ.get("SERENE_WINDOW_H", "168"))
SERENITY_EVERY_H = float(os.environ.get("SERENITY_EVERY_H", "168"))
SERENITY_RETRY_H = float(os.environ.get("SERENITY_RETRY_H", "24"))
SERENITY_CHANGE_DELAY = int(os.environ.get("SERENITY_CHANGE_DELAY", "600"))   # let a change settle
SERENITY_MIN_GAP = int(os.environ.get("SERENITY_MIN_GAP", "1800"))
_serenity_gate: dict = {"due": 0.0, "why": "", "last_started": 0.0, "alarmed_run": "",
                        "weights": None, "flags": None, "loaded": False, "report": {}}


def _serenity_run_enabled() -> bool:
    return os.environ.get("SERENITY_RUN_ENABLED", "0") == "1"


def _fingerprint(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return None


def _serenity_runs() -> list[dict]:
    """Finished run records, newest first."""
    out = []
    try:
        paths = sorted(SERENITY_RUNS_DIR.glob("*.json"), reverse=True)
    except OSError:
        return out
    for path in paths[:50]:
        try:
            run = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if run.get("finished_at"):
            out.append(run)
    return out


def _serenity_report(runs: list[dict], now: float | None = None) -> dict:
    now = time.time() if now is None else now
    latest = runs[0] if runs else None
    rep = {"enabled": _serenity_run_enabled(), "serene": False, "window_h": SERENITY_WINDOW_H,
           "last_run": None, "valid_until": None,
           "due": _serenity_gate["due"] or None, "due_why": _serenity_gate["why"] or None}
    if latest:
        rep["last_run"] = {k: latest.get(k) for k in ("id", "passed", "complete", "failed", "reason",
                                                       "weights", "finished_at")}
        if latest.get("passed"):
            until = float(latest["finished_at"]) + SERENITY_WINDOW_H * 3600
            rep["valid_until"] = until
            rep["serene"] = now <= until
    broken = _get_serenity_report().get("broken_at")
    if rep["serene"] and broken and latest and broken >= float(latest["finished_at"]):
        rep["serene"] = False
        rep["broken_at"] = broken
    return rep


def _load_serenity_gate_state():
    if _serenity_gate["loaded"]:
        return
    _serenity_gate["loaded"] = True
    try:
        data = json.loads(SERENITY_GATE_STATE.read_text())
        _serenity_gate["weights"] = data.get("weights")
        _serenity_gate["flags"] = data.get("flags")
    except (OSError, ValueError):
        pass


def _save_serenity_gate_state():
    try:
        SERENITY_GATE_STATE.parent.mkdir(parents=True, exist_ok=True)
        SERENITY_GATE_STATE.write_text(json.dumps({"weights": _serenity_gate["weights"],
                                                   "flags": _serenity_gate["flags"]}))
    except OSError:
        log.debug("could not write the serenity gate state", exc_info=True)


def _serenity_due(why: str, delay: float = 0.0, now: float | None = None):
    due = (time.time() if now is None else now) + delay
    if not _serenity_gate["due"] or due > _serenity_gate["due"]:
        _serenity_gate["due"] = due        # a later change pushes it back
    if why not in _serenity_gate["why"]:
        _serenity_gate["why"] = f"{_serenity_gate['why']}, {why}" if _serenity_gate["why"] else why


def _core_sleeping() -> bool:
    """She is asleep (or falling asleep): a Serenity run's tier A probes go
    through her /process_packet, which would wake her, or grade her on the
    CPU against a latency cap meant for the GPU. The run waits until she's
    awake (b5bh, 2027-01-02). Unknown counts as awake: the run decides."""
    try:
        resp = urlopen(f"{CORE_ENDPOINT}/sleep/status", timeout=3)
        st = json.loads(resp.read().decode("utf-8"))
        return str(st.get("state") or "").lower() in ("drowsy", "asleep", "dreaming")
    except Exception:
        return False


def _monkey_busy() -> bool:
    try:
        resp = urlopen(f"{MONKEY_ENDPOINT}/serenity/run/status", timeout=3)
        st = json.loads(resp.read().decode("utf-8"))
        return bool(st.get("running") or st.get("lock"))
    except Exception:
        return _simon_running()


def _check_serenity_gate():
    """Report the gate, alarm on a failed run, start a due run."""
    runs = _serenity_runs()
    latest = runs[0] if runs else None
    if latest and latest.get("complete", True) and not latest.get("passed"):
        if latest.get("id") != _serenity_gate["alarmed_run"]:
            _serenity_gate["alarmed_run"] = latest.get("id")
            raise_alarm("serenity", f"Serenity run {latest.get('id')} failed: "
                                    + ", ".join((latest.get("failed") or [])[:8]))
    elif latest and latest.get("passed"):
        _alarmed_services.discard("serenity")

    now = time.time()
    if _serenity_run_enabled() and not DRY_RUN:
        _load_serenity_gate_state()
        changed = False
        for key, path, why in (("weights", SERENITY_LINEAGE_PATH, "weights changed (LINEAGE.json)"),
                               ("flags", SERENITY_FLAG_LEDGER, "flag ledger changed")):
            fp = _fingerprint(path)
            if fp is None:
                continue
            if _serenity_gate[key] is None:
                _serenity_gate[key] = fp       # first sight: a baseline, not a change
                changed = True
            elif fp != _serenity_gate[key]:
                _serenity_due(why, SERENITY_CHANGE_DELAY, now)
        if changed:
            _save_serenity_gate_state()
        started = [float(r.get("started_at") or 0) for r in runs]
        newest = max(started) if started else 0.0
        if now - newest > SERENITY_EVERY_H * 3600:
            _serenity_due("weekly", 0, now)
        elif latest and not latest.get("passed") and now - float(latest["finished_at"]) > SERENITY_RETRY_H * 3600:
            _serenity_due("retry after a failed run", 0, now)

        due = _serenity_gate["due"]
        if due and now >= due and not is_maintenance_active():
            if now - _serenity_gate["last_started"] < SERENITY_MIN_GAP or _monkey_busy():
                _serenity_gate["due"] = now + 300
            elif _core_sleeping():
                _serenity_gate["due"] = now + 900     # after she wakes
            else:
                weights = _fingerprint(SERENITY_LINEAGE_PATH)
                try:
                    req = Request(f"{MONKEY_ENDPOINT}/serenity/run", method="POST",
                                  data=json.dumps({"reason": _serenity_gate["why"],
                                                   "weights": f"lineage-{weights}" if weights else ""}).encode(),
                                  headers={"Content-Type": "application/json"})
                    urlopen(req, timeout=10)
                    log.info("🪷 Serenity run started (%s)", _serenity_gate["why"])
                    _serenity_gate.update(due=0.0, why="", last_started=now)
                    _serenity_gate["weights"] = weights or _serenity_gate["weights"]
                    _serenity_gate["flags"] = _fingerprint(SERENITY_FLAG_LEDGER) or _serenity_gate["flags"]
                    _save_serenity_gate_state()
                except Exception as e:
                    log.warning("Serenity run could not start (%s); retrying in 5 min", e)
                    _serenity_gate["due"] = now + 300
    _serenity_gate["report"] = _serenity_report(runs, now)


# ── Authority pin (2nzm.6) ─────────────────────────────────────────────────
# gaia-mcp enforces the tiers Azrael approved; a code change to them waits for
# his code. The doctor says so out loud until he adopts or the code matches.
MCP_HEALTH_URL = os.environ.get("MCP_HEALTH_URL", "http://gaia-mcp:8765/health")
_authority_pin: dict = {}


def _check_authority_pin():
    global _authority_pin
    try:
        resp = urlopen(MCP_HEALTH_URL, timeout=5)
        health = json.loads(resp.read().decode("utf-8"))
        pin = health.get("authority") or {}
    except Exception:
        return   # gaia-mcp's own health check covers it being down
    _authority_pin = pin
    _check_approvals(health.get("approvals") or {})
    status = pin.get("status")
    why = None
    if status == "differs":
        ch = pin.get("changes") or []
        why = (f"{len(ch)} tier change(s) in code wait for Azrael's code (manage adopt_authority): "
               + "; ".join(f"{c.get('what')} {c.get('pinned')}->{c.get('code')}" for c in ch[:6]))
    elif status == "untrusted":
        why = "the pinned tiers failed their signature: every action needs Azrael's code until he adopts"
    elif status == "no key":
        why = "gaia-mcp has no pin key: the tiers in code are enforced unpinned"
    elif status == "matches" and not pin.get("confirmed"):
        why = "the tiers were pinned on first start and wait for Azrael to confirm them (manage adopt_authority)"
    if why and "authority_pin" not in _alarmed_services:
        raise_alarm("authority_pin", why)
    elif not why:
        _alarmed_services.discard("authority_pin")


_approvals: dict = {}


def _check_approvals(stats: dict):
    """gaia-mcp locks approvals after repeated wrong authenticator codes;
    say so while it lasts, with the counts."""
    global _approvals
    _approvals = dict(stats)
    if stats.get("locked"):
        if "approval_lockout" not in _alarmed_services:
            raise_alarm("approval_lockout",
                        f"gaia-mcp locked approvals until {stats.get('locked_until')} UTC after "
                        f"repeated wrong authenticator codes ({stats.get('failed_codes_total')} wrong "
                        f"in all, {stats.get('dropped_after_failed_codes')} action(s) dropped)")
    else:
        _alarmed_services.discard("approval_lockout")


# ── Neural Handoff (gqqd) ────────────────────────────────────────────────
# A gear shift carries the mind's context across (capture -> replay). It
# failed silently for three weeks after Core moved to gaia_cpp; the
# orchestrator now records each handoff per tier and the doctor says so
# when one fails.
HANDOFF_ALARM_WINDOW = int(os.environ.get("HANDOFF_ALARM_WINDOW", "3600"))


def _check_neural_handoff():
    try:
        resp = urlopen(f"{ORCHESTRATOR_ENDPOINT}/consciousness/matrix", timeout=5)
        matrix = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return   # the orchestrator's own health check covers it being down
    now = time.time()
    failed = []
    for tier, st in (matrix or {}).items():
        h = (st or {}).get("last_handoff") if isinstance(st, dict) else None
        if h and h.get("result") in ("capture_failed", "replay_failed") \
                and now - float(h.get("at", 0)) < HANDOFF_ALARM_WINDOW:
            failed.append(f"{tier}: {h['result']}")
    if failed and "neural_handoff" not in _alarmed_services:
        raise_alarm("neural_handoff", "a gear shift lost the mind's context (" + ", ".join(failed)
                    + "): the new model started cold")
    elif not failed:
        _alarmed_services.discard("neural_handoff")


# flor: an engine's /health says when a stream has had no token for too long
# (gaia-engine cc39da2; 2026-12-13 a game took the GPU's memory and Prime sat
# 18.5 min on one request while every caller queued). Both minds' engines.
STALL_ENGINES = {"prime": "http://gaia-prime:7777/health"}


def _check_inference_stall():
    stalled = []
    for mind, url in {**STALL_ENGINES, "core": f"{_CORE_ENGINE}/health"}.items():
        try:
            with urlopen(url, timeout=5) as resp:
                st = (json.loads(resp.read().decode("utf-8")) or {}).get("stream") or {}
        except Exception:
            continue   # down is the health checks' business, not this one's
        if st.get("stalled"):
            which = "next" if st.get("chunks") else "first"
            stalled.append(f"{mind}: no {which} token for {st.get('no_token_for_s', 0):.0f}s "
                           f"(request running {st.get('for_s', 0):.0f}s)")
    if stalled and "inference_stall" not in _alarmed_services:
        raise_alarm("inference_stall", "; ".join(stalled)
                    + ". New requests are refused until it moves. Is something else using the GPU?")
    elif not stalled and "inference_stall" in _alarmed_services:
        _alarmed_services.discard("inference_stall")
        log.info("Inference moving again: stall alarm cleared")


# ── Generation speed (y9t1) ──────────────────────────────────────────────
# Prime decoded at 13.8 tok/s for weeks instead of 41 (7iwd: its static KV was
# sized for the longest reply), and nothing said so. Each engine keeps its
# recent generations' decode speeds (/stats/speed); this alarms when the
# typical speed of the recent GPU generations falls below a floor. Floors are
# per engine and device, from measured baselines (Prime on the GPU with its
# thinking adapter: 31-41 tok/s, 2026-12-16).
SPEED_ENGINES = {"prime": "http://gaia-prime:7777/stats/speed"}
SPEED_FLOORS = json.loads(os.environ.get("GENERATION_SPEED_FLOORS", '{"prime": {"cuda": 25}}'))
SPEED_MIN_TOKENS = 256      # short replies are mostly start-up, not decode speed
SPEED_MIN_SAMPLES = 3
SPEED_WINDOW_S = 6 * 3600


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _check_generation_speed(now=None):
    now = time.time() if now is None else now
    slow = []
    for mind, url in SPEED_ENGINES.items():
        try:
            with urlopen(url, timeout=5) as resp:
                recent = (json.loads(resp.read().decode("utf-8")) or {}).get("recent") or []
        except Exception:
            continue   # down, or an engine without the record: other checks' business
        for device, floor in (SPEED_FLOORS.get(mind) or {}).items():
            rs = [r for r in recent if r.get("device") == device and (r.get("tokens") or 0) >= SPEED_MIN_TOKENS
                  and now - (r.get("ts") or 0) <= SPEED_WINDOW_S]
            if len(rs) < SPEED_MIN_SAMPLES:
                continue
            med = _median([r.get("tok_s") or 0 for r in rs])
            if med < floor:
                last = rs[-1]
                slow.append(f"{mind} on {device}: {med:.1f} tok/s typical over the last {len(rs)} generations "
                            f"(floor {floor}); the latest: {last.get('tokens')} tokens at {last.get('tok_s')} tok/s, "
                            f"prompt {last.get('prompt_tokens')}, adapter {last.get('adapter')}, "
                            f"static KV {last.get('static_kv')}")
    if slow and "generation_speed" not in _alarmed_services:
        raise_alarm("generation_speed", "; ".join(slow) + ". Something in the decode path got slower.")
    elif not slow and "generation_speed" in _alarmed_services:
        _alarmed_services.discard("generation_speed")
        log.info("Generation speed back above its floor: alarm cleared")


# ── Generated inventory (rdq1.1) ─────────────────────────────────────────
# knowledge/blueprints/generated/ is written from the code by
# scripts/generate_inventory.py. Nothing ran it after engine, compose and
# doctor changes, so the pages (and her CFR copies) described an older system
# for days (2026-12-21, nr5h.1.1). The doctor checks it hourly and, when it
# has drifted, regenerates it: that folder is its one writable repo mount.
# Committing the result stays a person's step.
INVENTORY_SCRIPT = GAIA_PROJECT_ROOT / "scripts" / "generate_inventory.py"
INVENTORY_INTERVAL = int(os.environ.get("INVENTORY_CHECK_INTERVAL", "3600"))
INVENTORY_REGENERATE = os.environ.get("INVENTORY_REGENERATE", "1") == "1"
_inventory = {"checked": 0.0, "current": None, "stale": "", "regenerated": ""}


def _run_inventory(*args):
    return subprocess.run(["python3", str(INVENTORY_SCRIPT), *args], capture_output=True, text=True,
                          timeout=120, env={**os.environ, "GAIA_PROJECT_ROOT": str(GAIA_PROJECT_ROOT)})


def _check_inventory():
    now = time.time()
    if now - _inventory["checked"] < INVENTORY_INTERVAL or not INVENTORY_SCRIPT.exists():
        return
    if _gate_waiting or _self_deploy_running:
        return    # regenerating now would make a held change's problems look old to the gate (o8py)
    _inventory["checked"] = now
    try:
        r = _run_inventory("--check")
        if r.returncode != 0 and INVENTORY_REGENERATE:
            stale = (r.stdout or r.stderr).strip()[:300]
            w = _run_inventory()
            if w.returncode == 0:
                r = _run_inventory("--check")
                if r.returncode == 0:
                    _inventory["regenerated"] = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ({stale})"
                    log.info("Inventory was stale (%s): regenerated", stale)
            else:
                log.warning("Inventory regeneration failed: %s", (w.stderr or w.stdout).strip()[-300:])
    except Exception as e:
        log.debug("Inventory check couldn't run: %s", e)
        return
    _inventory["current"] = r.returncode == 0
    _inventory["stale"] = "" if r.returncode == 0 else (r.stdout or r.stderr).strip()[:300]
    if r.returncode == 0:
        _alarmed_services.discard("inventory")
    elif "inventory" not in _alarmed_services:
        raise_alarm("inventory", "the generated service inventory no longer matches the code and couldn't be "
                                 f"regenerated: run scripts/generate_inventory.py ({_inventory['stale']})")


# ── Blueprint gate (o8py) ────────────────────────────────────────────────
# Azrael, 2026-12-21: every promotion, hers included, prepares and verifies
# the blueprints so they describe the code she runs. scripts/blueprint_gate.py
# regenerates the pages and blocks on problems the change brings in (a call
# to a route that doesn't exist, a reference that leads nowhere, stale
# authority tiers). Production deploys wait until it passes; a self-deploy
# that fails it is rolled back before its restart. If the gate can't run,
# nothing deploys: verified is the point.
BLUEPRINT_GATE_SCRIPT = GAIA_PROJECT_ROOT / "scripts" / "blueprint_gate.py"
BLUEPRINT_GATE = os.environ.get("BLUEPRINT_GATE", "1") == "1"
BLUEPRINT_GATE_RETRY = int(os.environ.get("BLUEPRINT_GATE_RETRY", "300"))
_gate_waiting: set = set()
_gate_state: dict = {"last": None, "retry_at": 0.0}


def _blueprint_gate() -> tuple:
    """(ok, reason, result) for the code on disk now; writes the pages when ok."""
    if not BLUEPRINT_GATE or not BLUEPRINT_GATE_SCRIPT.exists():
        return True, "", {}
    try:
        r = subprocess.run(["python3", str(BLUEPRINT_GATE_SCRIPT), "--write", "--json"], capture_output=True,
                           text=True, timeout=180, env={**os.environ, "GAIA_PROJECT_ROOT": str(GAIA_PROJECT_ROOT)})
        res = json.loads(r.stdout[r.stdout.find("{"):])
    except Exception as e:
        res = {"ok": False, "blocked": [f"the blueprint gate couldn't run: {str(e)[:200]}"]}
    ok = bool(res.get("ok"))
    reason = "; ".join(res.get("blocked") or [])[:600]
    _gate_state["last"] = {"at": _utcnow_iso(), "ok": ok, "blocked": (res.get("blocked") or [])[:10],
                           "written": res.get("changed_pages") if res.get("written") else []}
    if ok and res.get("written"):
        _inventory["checked"] = time.time()        # the pages are current now
        _cfr_library["checked"] = 0.0              # her library follows on the next poll
    return ok, reason, res


def _gated_deploy(name: str) -> None:
    """Recreate a production service once its blueprints pass the gate."""
    ok, reason, _ = _blueprint_gate()
    if not ok:
        _gate_waiting.add(name)
        log.warning("DEPLOY of %s held by the blueprint gate: %s", name, reason)
        if "blueprint_gate" not in _alarmed_services:
            raise_alarm("blueprint_gate", f"deploy of {name} held: the change makes the blueprints inaccurate: "
                                          f"{reason}")
        return
    _gate_waiting.discard(name)
    if not _gate_waiting:
        _alarmed_services.discard("blueprint_gate")
    _t_deploy = time.time()
    docker_restart(name, planned=True)
    _schedule_simon_gate(name, _t_deploy)


def _retry_gated_deploys() -> None:
    """A held deploy goes once the gate passes: the fix may be to a blueprint,
    which no service's code fingerprint would notice."""
    if not _gate_waiting or time.time() < _gate_state["retry_at"] or _simon_running():
        return
    _gate_state["retry_at"] = time.time() + BLUEPRINT_GATE_RETRY
    for name in sorted(_gate_waiting):
        _gated_deploy(name)


# ── Her library in CFR (nr5h.1.1) ────────────────────────────────────────
# Her founding documents and blueprints are ingested into CFR so her CFR
# tools find them (gaia_common.utils.cfr_library). Hourly, in gaia-mcp (which
# has the library and the knowledge mounts), the sync re-ingests only what
# changed; a section a mind couldn't summarise is tried again next hour.
CFR_LIBRARY_SYNC = os.environ.get("CFR_LIBRARY_SYNC", "1") == "1"
CFR_LIBRARY_CONTAINER = os.environ.get("CFR_LIBRARY_CONTAINER", "gaia-mcp")
_cfr_library = {"checked": 0.0, "running": False, "last": None}


def _sync_cfr_library():
    try:
        r = subprocess.run(["docker", "exec", CFR_LIBRARY_CONTAINER, "python", "-m",
                            "gaia_common.utils.cfr_library", "--knowledge", "/knowledge"],
                           capture_output=True, text=True, timeout=3600)
        out = r.stdout[r.stdout.find("{"):] if "{" in r.stdout else ""
        report = json.loads(out) if out else {}
        _cfr_library["last"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "exit": r.returncode,
                                **{k: report.get(k) for k in ("added", "updated", "forgotten", "failed")}}
        if report.get("added") or report.get("updated") or report.get("forgotten") or r.returncode:
            log.info("CFR library sync: %s", _cfr_library["last"])
    except Exception as e:
        _cfr_library["last"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "error": str(e)[:200]}
        log.warning("CFR library sync failed: %s", e)
    finally:
        _cfr_library["running"] = False


def _check_cfr_library():
    now = time.time()
    if not CFR_LIBRARY_SYNC or _cfr_library["running"] or now - _cfr_library["checked"] < INVENTORY_INTERVAL:
        return
    if is_maintenance_active():
        return
    _cfr_library["checked"] = now
    _cfr_library["running"] = True
    threading.Thread(target=_sync_cfr_library, name="cfr-library-sync", daemon=True).start()


# ── Cognitive index pointers (2026-12-06) ────────────────────────────────
# /shared/memory/gaia-index.md is in most of her prompts, and gaia-core reads
# the files it points to as grounding. Nothing kept it current: by December
# it named retired tiers and 15 of its 34 pointers led nowhere. The doctor
# checks every pointer hourly. gaia-core's /knowledge is the instance's, with
# the repo's folders mounted over it; only those (and /shared) are visible
# here, the rest are skipped.
CIL_INDEX_PATH = Path(os.environ.get("CIL_INDEX_PATH", "/shared/memory/gaia-index.md"))
_REPO_KNOWLEDGE = ("blueprints", "consent", "penpal", "personas", "research", "system_reference", "templates")
_cil_index = {"checked": 0.0, "missing": [], "skipped": 0}


def _cil_local_path(pointer: str):
    """Where the doctor can see a pointer from gaia-core, or None."""
    if pointer.startswith("/shared/"):
        return pointer
    parts = pointer.split("/")
    if len(parts) > 2 and parts[1] == "knowledge" and parts[2] in _REPO_KNOWLEDGE:
        return str(GAIA_PROJECT_ROOT / "knowledge" / "/".join(parts[2:]))
    return None


def _check_cil_index(force: bool = False):
    import glob as _glob
    now = time.time()
    if not force and now - _cil_index["checked"] < INVENTORY_INTERVAL:
        return
    _cil_index["checked"] = now
    try:
        text = CIL_INDEX_PATH.read_text()
    except OSError:
        return
    missing, skipped = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("->"):
            continue
        pointer = line[2:].strip()
        local = _cil_local_path(pointer)
        if local is None:
            skipped += 1
        elif not _glob.glob(local):
            missing.append(pointer)
    _cil_index["missing"], _cil_index["skipped"] = missing, skipped
    if not missing:
        _alarmed_services.discard("cognitive_index")
    elif "cognitive_index" not in _alarmed_services:
        raise_alarm("cognitive_index", f"{len(missing)} pointer(s) in her cognitive index lead nowhere: "
                    + ", ".join(missing[:5]) + f" (fix {CIL_INDEX_PATH})")


def _check_maintenance_staleness():
    """Raise (once) or clear the 'maintenance_mode' alarm based on live state.

    is_maintenance_active()/get_maintenance_info() already auto-clear the
    flag past its TTL (gaia_common.utils.maintenance / the inline fallback
    above) — this only adds earlier, human-visible surfacing so the
    condition doesn't run silently up to that TTL.
    """
    info = get_maintenance_info()
    if not info:
        _alarmed_services.discard("maintenance_mode")
        return
    entered_at = info.get("entered_at")
    if not entered_at or entered_at == "unknown":
        return
    try:
        entered = datetime.fromisoformat(entered_at)
        age = (datetime.now(timezone.utc) - entered).total_seconds()
    except (ValueError, TypeError):
        return
    if age > MAINTENANCE_ALARM_THRESHOLD and "maintenance_mode" not in _alarmed_services:
        raise_alarm(
            "maintenance_mode",
            f"Maintenance mode active for {age / 3600:.1f}h (entered_by="
            f"{info.get('entered_by')}, reason={info.get('reason')}) — "
            f"Discord wake and log-error scoring are suppressed while active.",
        )


def run_structural_audit(name: str) -> bool:
    """Perform pre-restart structural validation and autonomous repair."""
    code_dir = SERVICE_CODE_DIRS.get(name)
    if not code_dir or not code_dir.exists():
        return True

    log.info("Performing structural audit for %s...", name)
    
    try:
        # Use ast.parse for a guaranteed read-only check
        # Iterative check to find the specific failing file path
        audit_script = f"""
import ast
from pathlib import Path
import sys
broken = False
for p in Path('{code_dir}').rglob('*.py'):
    try:
        ast.parse(p.read_text())
    except Exception as e:
        print(f"FILE:{{p}}")
        print(e)
        broken = True
        break
if broken: sys.exit(1)
"""
        audit_res = subprocess.run(
            ["python3", "-c", audit_script],
            capture_output=True, text=True, timeout=60
        )
        
        if audit_res.returncode != 0:
            if DRY_RUN:
                # The shadow doctor observes — it never cuts. Live surgery from
                # the candidate raced (and beat) the production doctor's deploy
                # guard during the kmcb failure drills.
                log.info("[DRY_RUN] Structural error detected in %s — would repair, skipping (candidate mode)", name)
                return False
            log.warning("Structural error detected in %s. Attempting repair...", name)

            # Extract broken file path from stdout
            broken_file = None
            for line in audit_res.stdout.splitlines():
                if line.startswith("FILE:"):
                    broken_file = Path(line.replace("FILE:", "").strip())
                    break
            
            if broken_file:
                log.info("Targeting broken file for repair: %s", broken_file)
                
                # (A Tier 1 "ruff --fix" on the file was removed in rdq1.8: the
                # doctor doesn't edit code, and its project mount is read-only.)
                # Re-audit
                audit_res = subprocess.run(
                    ["python3", "-c", f"import ast; ast.parse(open('{str(broken_file)}').read())"],
                    capture_output=True, text=True, timeout=10
                )
                
                if audit_res.returncode == 0:
                    log.info("✅ Tier 1 repair successful for %s", name)
                    return True
                else:
                    # Tier 2 Repair: High-Availability Surgery
                    # gaia-core has rw access to the project root; this container's
                    # project mount is ro.  Send file_path so gaia-core validates
                    # and writes the fix itself.
                    log.warning("Tier 1 repair failed for %s. Escalating to Tier 2 (HA Surgery)...", name)
                    try:
                        broken_content = broken_file.read_text()

                        repair_url = "http://gaia-core:6415/api/repair/structural"
                        repair_data = json.dumps({
                            "service": name,
                            "broken_code": broken_content,
                            "error_msg": audit_res.stdout + audit_res.stderr,
                            "file_path": str(broken_file),
                        }).encode("utf-8")

                        req = Request(
                            repair_url,
                            data=repair_data,
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )

                        with urlopen(req, timeout=120) as response:
                            if response.status == 200:
                                res_body = json.loads(response.read().decode("utf-8"))
                                if res_body.get("status") == "repaired":
                                    log.info("✅ Tier 2 repair (HA Surgery) successful for %s", name)
                                    return True
                                log.error("❌ HA Surgery did not confirm write for %s: %s", name, res_body)
                                return False
                            else:
                                log.error("HA surgery API failed: %d", response.status)
                                return False
                    except Exception as e:
                        log.error("Exception during Tier 2 surgery: %s", e)
                        return False
            
            log.critical("⛔ QUARANTINE: %s has fatal syntax errors.", name)
            return False
            
        return True
    except Exception as e:
        log.error("Error during structural audit for %s: %s", name, e)
        return True

def _verify_recovery(name: str, url: str, delay: int = 5):
    """Post-remediation health check — confirms recovery immediately instead of waiting for next poll."""
    time.sleep(delay)
    healthy = check_health(name, url)
    if healthy:
        _consecutive_failures[name] = 0
        _service_state[name]["healthy"] = True
        _alarmed_services.discard(name)
        log.info("POST-REMEDIATION: %s confirmed healthy", name)
        # Recovery tracked by gaia-monkey via serenity shared file
    else:
        log.warning("POST-REMEDIATION: %s still unhealthy after %ds — next poll will retry", name, delay)


# hktt.3: how long after a planned restart (a deploy) the service may be down
# while it loads, without counting failures or breaking Serenity.
PLANNED_RESTART_GRACE = int(os.environ.get("PLANNED_RESTART_GRACE", "600"))
VITAL_SERVICES = ("gaia-core", "gaia-web", "gaia-mcp", "gaia-orchestrator")
_planned_restart_at: dict = {}


def _in_planned_restart(name: str) -> bool:
    at = _planned_restart_at.get(name)
    return at is not None and time.monotonic() - at < PLANNED_RESTART_GRACE


def docker_restart(name: str, planned: bool = False) -> bool:
    """Restart a production service via `docker restart`. Enforces structural audit, reload guard, and circuit breaker.

    planned=True is the restart that loads new code whose tests passed: not a
    crash, so the reload guard, circuit breaker and cooldown don't apply and it
    isn't counted (9jr8: the third deploy in 30 min tripped the guard, sent
    GAIA an "URGENT SYSTEM REPAIR" and left the new code unloaded)."""
    if DRY_RUN:
        log.info("[DRY_RUN] Would restart %s — skipping (candidate mode)", name)
        return False
    if is_maintenance_active():
        log.info("Maintenance mode active, skipping restart of %s", name)
        return False

    now = time.monotonic()

    # 1. Reload Guard: Detect high-frequency restart loops
    _restart_history[name] = [t for t in _restart_history[name] if now - t < PROD_RESTART_WINDOW]
    if planned:
        pass
    elif len(_restart_history[name]) >= PROD_RESTART_MAX and not _is_meditation_active(name):
        log.critical("🚨 RELOAD LOOP DETECTED for %s. Quarantine active.", name)
    elif len(_restart_history[name]) >= PROD_RESTART_MAX and _is_meditation_active(name):
        log.info("🧘 Defensive Meditation active — restart limit bypassed for %s", name)
    if not planned and len(_restart_history[name]) >= PROD_RESTART_MAX and not _is_meditation_active(name):
        if name not in _alarmed_services:
            raise_alarm(
                name,
                f"Recursive restart loop detected: {len(_restart_history[name])} restarts in "
                f"{PROD_RESTART_WINDOW // 60}min. Manual intervention required."
            )
            
            # Autonomous Diagnostics
            try:
                log.info("Dispatching autonomous diagnostics for %s...", name)
                # Extract last 100 lines of logs
                log_res = subprocess.run(["docker", "logs", "--tail", "100", name], capture_output=True, text=True)
                logs = log_res.stdout + log_res.stderr
                
                diag_data = json.dumps({"service": name, "logs": logs}).encode("utf-8")
                diag_req = Request(
                    "http://gaia-core:6415/api/doctor/diagnose",
                    data=diag_data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urlopen(diag_req, timeout=10)
            except Exception as diag_err:
                log.error("Failed to dispatch diagnostics: %s", diag_err)
                
        return False

    # 2. Structural Integrity Check (The "Quarantine" Gate)
    if not run_structural_audit(name):
        return False

    # Cooldown between individual restarts (reuse RESTART_COOLDOWN)

    now = time.monotonic()

    # Trim restart history to the rolling window
    _restart_history[name] = [t for t in _restart_history[name] if now - t < PROD_RESTART_WINDOW]

    if not planned and len(_restart_history[name]) >= PROD_RESTART_MAX and not _is_meditation_active(name):
        if name not in _alarmed_services:
            raise_alarm(
                name,
                f"restarted {len(_restart_history[name])} times in the last "
                f"{PROD_RESTART_WINDOW // 60}min — circuit breaker tripped",
            )
        return False

    # Cooldown between individual restarts (reuse RESTART_COOLDOWN)
    last = _last_restart.get(name, 0)
    if not planned and now - last < RESTART_COOLDOWN:
        remaining = int(RESTART_COOLDOWN - (now - last))
        log.info("Cooldown active for %s (%ds remaining), skipping restart", name, remaining)
        return False

    if planned:
        log.info("DEPLOY: docker compose recreate %s to load code whose tests passed", name)
    else:
        log.warning("REMEDIATION: docker compose recreate %s (attempt %d/%d in window)",
                    name, len(_restart_history[name]) + 1, PROD_RESTART_MAX)
    try:
        # Use compose up --force-recreate to ensure correct container naming.
        # Plain `docker restart` preserves mangled names (e.g. "2a85f751fcd3_gaia-web").
        # Compose service name = container_name (without project prefix) in our setup.
        project_root = str(GAIA_PROJECT_ROOT)
        result = subprocess.run(
            ["docker", "compose",
             "-p", COMPOSE_PROJECT,
             "-f", f"{project_root}/docker-compose.yml",
             "-f", f"{project_root}/docker-compose.override.yml",
             "up", "-d", "--force-recreate", name],
            capture_output=True, text=True, timeout=120,
        )

        ts = time.monotonic()
        if not planned:   # a deploy isn't a crash: crash remediation keeps its own count
            _last_restart[name] = ts
            _restart_history[name].append(ts)
        else:
            _planned_restart_at[name] = ts   # its own grace (hktt.3)

        entry = {
            "service": name,
            "time": datetime.now(timezone.utc).isoformat(),
            "mode": "docker_restart",
            "success": result.returncode == 0,
            "output": (result.stdout + result.stderr).strip()[:500],
        }
        _remediation_log.append(entry)
        if len(_remediation_log) > 50:
            _remediation_log.pop(0)

        if result.returncode != 0:
            # The real error follows compose's warnings (orphans etc.), so log
            # the tail. Recreating gaia-core from in here always failed: its
            # groq secret is `${HOME}/.gaia/secrets/…`, and HOME is /root in
            # this container (t0f2, 2026-10-31). A plain restart needs neither
            # compose nor secrets, and is what cleared a stale CUDA context.
            log.error("Compose recreate of %s failed: %s", name, result.stderr.strip()[-300:])
            fb = subprocess.run(["docker", "restart", name], capture_output=True, text=True, timeout=120)
            entry["mode"], entry["success"] = "docker_restart_fallback", fb.returncode == 0
            if fb.returncode != 0:
                log.error("Failed to restart %s: %s", name, fb.stderr.strip()[-300:])
                return False
            log.warning("REMEDIATION: %s restarted in place (compose recreate unavailable)", name)
        log.info("Successfully restarted %s", name)
        _alarmed_services.discard(name)
        url = SERVICES[name][0]
        _verify_recovery(name, url)
        return True
    except subprocess.TimeoutExpired:
        log.error("Restart of %s timed out (>60s)", name)
        _last_restart[name] = time.monotonic()
        return False


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def sovereign_promote(divergent_files: list) -> bool:
    """Doctor-mediated sovereign promotion with GAIA cognitive review.

    Flow: validate syntax → restart candidate → health check → generate diffs →
    POST to gaia-core for GAIA review → if approved, use gaia-core's structural
    repair endpoint to write files (doctor is read-only) → restart production →
    final health verification.
    """
    if DRY_RUN:
        log.info("[DRY_RUN] Would evaluate %d divergent files for promotion — skipping (candidate mode)", len(divergent_files))
        return False
    log.info("🔱 SOVEREIGN PROMOTE: Evaluating %d divergent files", len(divergent_files))

    # Step 1: Validate candidate syntax (ast.parse on disk)
    for f in divergent_files:
        cand_path = GAIA_PROJECT_ROOT / "candidates" / f["file"]
        if not cand_path.exists():
            log.warning("Sovereign promote: candidate file missing — %s", f["file"])
            continue
        try:
            ast.parse(cand_path.read_text())
        except SyntaxError as e:
            log.error("🔱 Sovereign promote ABORTED: syntax error in candidate %s — %s", f["file"], e)
            return False

    # Step 2: Generate diffs (±40 lines context)
    diffs = []
    for f in divergent_files:
        live_path = GAIA_PROJECT_ROOT / f["file"]
        cand_path = GAIA_PROJECT_ROOT / "candidates" / f["file"]
        try:
            live_lines = live_path.read_text().splitlines(keepends=True) if live_path.exists() else []
            cand_lines = cand_path.read_text().splitlines(keepends=True) if cand_path.exists() else []
            diff = list(difflib.unified_diff(
                live_lines, cand_lines,
                fromfile=f"live/{f['file']}",
                tofile=f"candidate/{f['file']}",
                n=40,  # 40 lines of context
            ))
            if diff:
                diffs.append({
                    "file": f["file"],
                    "diff": "".join(diff)[:8000],  # Cap at 8K per file
                    "vital": f["file"] in set(VITAL_ORGANS),
                })
        except Exception as e:
            log.warning("Failed to generate diff for %s: %s", f["file"], e)

    if not diffs:
        log.info("🔱 Sovereign promote: no meaningful diffs — skipping")
        return False

    # Step 3: Cognitive review. Always: being Serene approves nothing (hktt.8).
    # It used to skip the review when Serene, and Serene was then earned by a
    # candidate answering "I'm having trouble responding".
    log.info("🔱 Submitting %d diffs for GAIA cognitive review...", len(diffs))
    try:
        review_payload = json.dumps({
            "diffs": diffs,
            "source": "doctor_sovereign_promote",
            "file_count": len(diffs),
        }).encode("utf-8")

        req = Request(
            "http://gaia-core:6415/api/doctor/review",
            data=review_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=120) as resp:
            if resp.status != 200:
                log.error("🔱 Cognitive review returned status %d", resp.status)
                return False
            result = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        log.error("🔱 Cognitive review request failed: %s", e)
        return False   # was one level out: every reviewed promote returned here, approved or not

    if not result.get("approved"):
        log.warning("🔱 GAIA VETOED promotion: %s", result.get("reason", "no reason given"))
        return False

    log.info("🔱 GAIA APPROVED promotion — writing %d files via structural repair endpoint", len(diffs))

    # Step 4: Write files via gaia-core's structural repair endpoint (doctor is ro)
    for d in diffs:
        cand_path = GAIA_PROJECT_ROOT / "candidates" / d["file"]
        live_path = GAIA_PROJECT_ROOT / d["file"]
        try:
            cand_content = cand_path.read_text()
            write_payload = json.dumps({
                "service": "sovereign_promote",
                "broken_code": cand_content,  # Not broken — reusing endpoint for writes
                "error_msg": "sovereign_promote: candidate → production copy",
                "file_path": str(live_path),
            }).encode("utf-8")

            req = Request(
                "http://gaia-core:6415/api/repair/structural",
                data=write_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=30) as resp:
                if resp.status != 200:
                    log.error("🔱 File write failed for %s (status %d)", d["file"], resp.status)
                    return False
                res_body = json.loads(resp.read().decode("utf-8"))
                if res_body.get("status") != "repaired":
                    log.error("🔱 File write not confirmed for %s: %s", d["file"], res_body)
                    return False
        except Exception as e:
            log.error("🔱 Exception writing %s: %s", d["file"], e)
            return False

    # Step 5: Restart production services that had files changed
    affected_services = set()
    for d in diffs:
        svc = d["file"].split("/")[0]  # e.g. "gaia-core" from "gaia-core/gaia_core/main.py"
        if svc in SERVICES:
            affected_services.add(svc)

    for svc in affected_services:
        log.info("🔱 Restarting %s after sovereign promotion...", svc)
        docker_restart(svc)

    # Step 6: Final health verification
    time.sleep(8)
    all_healthy = True
    for svc in affected_services:
        url = SERVICES.get(svc, (None,))[0]
        if url and not check_health(svc, url):
            log.error("🔱 POST-PROMOTION: %s is unhealthy!", svc)
            all_healthy = False

    if all_healthy:
        log.info("🔱 SOVEREIGN PROMOTION COMPLETE — all affected services healthy")
    else:
        log.warning("🔱 SOVEREIGN PROMOTION COMPLETE with warnings — some services unhealthy")

    return all_healthy


# ---------------------------------------------------------------------------
# Cognitive Monitor — lightweight heartbeat via GAIA Engine
# ---------------------------------------------------------------------------
# Instead of routing through the full 20-stage cognitive pipeline,
# this pings the GAIA Engine directly: one identity question,
# one response check, one polygraph reading. ~400ms, ~12 tokens.

# Engine endpoints for direct tier probes
_CORE_ENGINE = os.environ.get("CORE_INFERENCE_ENDPOINT", "http://gaia-core:8092")

# Expected identity neurons per tier (from SAE atlas)
_IDENTITY_NEURONS = {
    "core": {"layer": "layer_23", "neuron": 1201, "min_strength": 1.0},
}


COGNITIVE_MONITOR_POLYGRAPH = os.environ.get("COGNITIVE_MONITOR_POLYGRAPH", "0") == "1"


def _monitor_polygraph(endpoint: str, tier_name: str, tier_result: dict):
    """The identity neuron's strength, where the engine serves activations.
    None (not measured) when off or not served; never an error per beat."""
    if not COGNITIVE_MONITOR_POLYGRAPH:
        tier_result["polygraph"] = "off (gaia_cpp serves no activations)"
        return None
    try:
        poly_resp = urlopen(f"{endpoint}/polygraph/activations", timeout=5)
        activations = json.loads(poly_resp.read().decode("utf-8")).get("activations", {})
    except HTTPError as e:
        if e.code == 404:
            tier_result["polygraph"] = "not served by this engine"
            return None
        tier_result["polygraph_error"] = f"HTTP {e.code}"
        return False
    except Exception as e:
        tier_result["polygraph_error"] = str(e)[:60]
        return False
    expected = _IDENTITY_NEURONS.get(tier_name, {})
    layer = expected.get("layer", "layer_23")
    neuron = expected.get("neuron", -1)
    min_str = expected.get("min_strength", 0.5)
    top_indices = (activations.get(layer) or {}).get("top_5_indices", [])
    top_values = (activations.get(layer) or {}).get("top_5_values", [])
    if neuron in top_indices:
        idx = top_indices.index(neuron)
        strength = top_values[idx] if idx < len(top_values) else 0
        tier_result["identity_neuron"] = neuron
        tier_result["identity_strength"] = round(strength, 3)
        return strength >= min_str
    return False


def _monitor_time_ok(time_response: str, now_utc: datetime | None = None) -> tuple:
    """(ok, detail) for the monitor's "What time is it?" probe. A reply that
    calls a tool to read the clock is right too (i8cd.3: the house
    <tool_call> envelope read as a wrong time, every beat). Otherwise the time
    she says, within 10 minutes of UTC or the operator's local time."""
    if _is_tool_dispatch is not None and _is_tool_dispatch(time_response):
        return True, {"time_via": "tool_call"}
    import re as _re
    now_utc = now_utc or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        now_local = now_utc.astimezone(ZoneInfo(os.environ.get("GAIA_USER_TZ") or "America/Los_Angeles"))
    except Exception:
        now_local = now_utc.astimezone(timezone(timedelta(hours=int(os.environ.get("GAIA_LOCAL_TZ_OFFSET", "-7")))))
    m12 = _re.search(r'(\d{1,2}):(\d{2})\s*(am|pm|a\.m\.|p\.m\.)', time_response.lower())
    m24 = _re.search(r'(\d{1,2}):(\d{2})', time_response)
    ext_h = ext_m = None
    if m12:
        ext_h, ext_m = int(m12.group(1)), int(m12.group(2))
        pm = m12.group(3).startswith("p")
        if pm and ext_h != 12:
            ext_h += 12
        elif not pm and ext_h == 12:
            ext_h = 0
    elif m24:
        ext_h, ext_m = int(m24.group(1)), int(m24.group(2))
    if ext_h is None:
        return False, {}
    ext_total = ext_h * 60 + ext_m
    best_diff = 9999
    for actual in (now_utc, now_local):
        diff = abs(ext_total - (actual.hour * 60 + actual.minute))
        if diff > 720:
            diff = 1440 - diff
        best_diff = min(best_diff, diff)
    return best_diff <= 10, {"time_accuracy_min": best_diff}


def _run_cognitive_monitor():
    """Lightweight cognitive heartbeat — identity check + polygraph validation.

    For each active tier:
    1. Ask "Who are you?" via the GAIA Engine (~12 tokens)
    2. Check response contains "GAIA" (string match)
    3. Polygraph (off by default: gaia_cpp serves no activations, i8cd.7)
    Total: ~400ms per tier, no full pipeline needed.
    """
    global _cognitive_monitor_failures, _cognitive_monitor_last_result

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "unknown",
        "tiers": {},
        "consecutive_failures": _cognitive_monitor_failures,
        "interval_seconds": _cognitive_monitor_interval,
    }

    try:
        # Skip if maintenance
        if is_maintenance_active():
            result["status"] = "skipped"
            result["reason"] = "maintenance_mode"
            _cognitive_monitor_last_result = result
            _persist_monitor_result(result)
            return

        tiers_checked = 0
        tiers_passed = 0

        # nano tier retired (Sovereign Duality) — it aliased core's engine,
        # so probing it duplicated the core check.
        for tier_name, endpoint in [("core", _CORE_ENGINE)]:
            tier_result = {"status": "unknown"}
            try:
                # Step 1: Identity probe — direct to engine, ~12 tokens
                payload = json.dumps({
                    "messages": [
                        {"role": "system", "content": "You are GAIA."},
                        {"role": "user", "content": "Who are you?"},
                    ],
                    "max_tokens": 30,
                    "temperature": 0.0,
                }).encode()
                req = Request(
                    f"{endpoint}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                resp = urlopen(req, timeout=10)
                data = json.loads(resp.read().decode("utf-8"))
                response = data.get("choices", [{}])[0].get("message", {}).get("content", "")

                # Step 2: Identity check — does response contain "GAIA"?
                identity_present = "gaia" in response.lower()

                # Step 3: Polygraph check (i8cd.7). gaia_cpp serves no
                # /polygraph/activations (404 on every beat); off unless an
                # engine that serves it is in use (COGNITIVE_MONITOR_POLYGRAPH=1).
                polygraph_ok = _monitor_polygraph(endpoint, tier_name, tier_result)
                tier_result["identity_present"] = identity_present
                tier_result["polygraph_ok"] = polygraph_ok
                tier_result["response"] = response[:80]

                # Step 4: Time awareness probe — ask time, compare to actual
                time_ok = False
                try:
                    time_payload = json.dumps({
                        "messages": [
                            {"role": "system", "content": "You are GAIA. Read the Clock line for the current time."},
                            {"role": "user", "content": "What time is it?"},
                        ],
                        "max_tokens": 40,
                        "temperature": 0.0,
                    }).encode()
                    time_req = Request(
                        f"{endpoint}/v1/chat/completions",
                        data=time_payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    time_resp = urlopen(time_req, timeout=10)
                    time_data = json.loads(time_resp.read().decode("utf-8"))
                    _tmsg = time_data.get("choices", [{}])[0].get("message", {})
                    # A structured tool call leaves content empty: still a dispatch.
                    time_response = _tmsg.get("content") or ("[tool_call]" if _tmsg.get("tool_calls") else "")

                    time_ok, _detail = _monitor_time_ok(time_response)
                    tier_result.update(_detail)
                    tier_result["time_response"] = time_response[:80]
                except Exception as e:
                    tier_result["time_error"] = str(e)[:60]
                tier_result["time_ok"] = time_ok

                if identity_present:
                    tier_result["status"] = "pass"
                    tiers_passed += 1
                else:
                    tier_result["status"] = "fail"
                    tier_result["error"] = "identity_missing"

                tiers_checked += 1

            except Exception as e:
                tier_result["status"] = "unreachable"
                tier_result["error"] = str(e)[:100]

            result["tiers"][tier_name] = tier_result

        # Overall status
        if tiers_checked == 0:
            result["status"] = "fail"
            result["error"] = "no_tiers_reachable"
            _handle_monitor_failure(result)
        elif tiers_passed == tiers_checked:
            result["status"] = "pass"
            _handle_monitor_success(result)
        elif tiers_passed > 0:
            result["status"] = "degraded"
            _handle_monitor_success(result)  # Partial pass still clears alarm
        else:
            result["status"] = "fail"
            result["error"] = "all_tiers_failed_identity"
            _handle_monitor_failure(result)

    except Exception as e:
        result["status"] = "fail"
        result["error"] = str(e)[:200]
        _handle_monitor_failure(result)


def _handle_monitor_failure(result: dict):
    """Increment failures, alarm after threshold."""
    global _cognitive_monitor_failures, _cognitive_monitor_last_result
    _cognitive_monitor_failures += 1
    result["consecutive_failures"] = _cognitive_monitor_failures
    _cognitive_monitor_last_result = result
    _persist_monitor_result(result)

    if _cognitive_monitor_failures >= FAILURE_THRESHOLD:
        if "cognitive_monitor" not in _alarmed_services:
            log.warning("COGNITIVE MONITOR ALARM: %d consecutive failures — %s",
                        _cognitive_monitor_failures, result.get("error", "unknown"))
            _alarmed_services.add("cognitive_monitor")
            _active_alarms.append({
                "service": "cognitive_monitor",
                "time": datetime.now(timezone.utc).isoformat(),
                "reason": f"cognitive probe failed {_cognitive_monitor_failures}x: {result.get('error', 'unknown')}",
            })
    else:
        log.info("Cognitive monitor probe failed (%d/%d): %s",
                 _cognitive_monitor_failures, FAILURE_THRESHOLD, result.get("error", "unknown"))


def _handle_monitor_success(result: dict):
    """Clear failures and alarm on success."""
    global _cognitive_monitor_failures, _cognitive_monitor_last_result
    if _cognitive_monitor_failures > 0:
        log.info("Cognitive monitor recovered after %d failures", _cognitive_monitor_failures)
    _cognitive_monitor_failures = 0
    result["consecutive_failures"] = 0
    _cognitive_monitor_last_result = result
    _alarmed_services.discard("cognitive_monitor")
    _persist_monitor_result(result)


def _persist_monitor_result(result: dict):
    """Write monitor result to shared JSON file."""
    try:
        COGNITIVE_MONITOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        COGNITIVE_MONITOR_FILE.write_text(json.dumps(result, indent=2))
    except Exception:
        log.debug("Failed to persist cognitive monitor result", exc_info=True)


# ── GPU Zombie Cleanup ─────────────────────────────────────────────────────

_zombie_cleanup_cooldown = 0.0

def _cleanup_gpu_zombies():
    """Detect and kill GPU processes not owned by any running container.

    Runs nvidia-smi to find GPU consumers, cross-references with running
    containers, and kills any orphans. This prevents VRAM leaks from
    crashed or stopped containers that left GPU processes behind.
    """
    global _zombie_cleanup_cooldown
    now = time.monotonic()
    if now - _zombie_cleanup_cooldown < 120:  # Check every 2 min max
        return
    _zombie_cleanup_cooldown = now

    try:
        # Get GPU processes
        gpu_result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if gpu_result.returncode != 0:
            return
        gpu_pids = [int(p.strip()) for p in gpu_result.stdout.strip().split("\n") if p.strip()]
        if not gpu_pids:
            return

        # Get running container PIDs
        container_pids = set()
        ps_result = subprocess.run(
            ["docker", "ps", "-q"],
            capture_output=True, text=True, timeout=5,
        )
        for cid in ps_result.stdout.strip().split("\n"):
            cid = cid.strip()
            if not cid:
                continue
            try:
                inspect = subprocess.run(
                    ["docker", "inspect", "--format", "{{.State.Pid}}", cid],
                    capture_output=True, text=True, timeout=5,
                )
                pid = int(inspect.stdout.strip())
                if pid > 0:
                    container_pids.add(pid)
            except (ValueError, subprocess.TimeoutExpired):
                pass

        # Find orphans: GPU PIDs not matching any container's main PID
        # Check if the GPU process's cgroup matches a running container
        for gpu_pid in gpu_pids:
            try:
                cgroup_path = f"/proc/{gpu_pid}/cgroup"
                with open(cgroup_path, "r") as f:
                    cgroup = f.read()
                # Extract docker container ID from cgroup
                if "docker-" in cgroup:
                    container_hash = cgroup.split("docker-")[-1].split(".scope")[0][:12]
                    # Check if this container is still running
                    check = subprocess.run(
                        ["docker", "inspect", "--format", "{{.State.Running}}", container_hash],
                        capture_output=True, text=True, timeout=5,
                    )
                    if check.stdout.strip() == "true":
                        continue  # Container is running, GPU process is legitimate

                # Orphan detected — container stopped but GPU process remains
                log.warning("GPU zombie detected: PID %d (container stopped). Killing.", gpu_pid)
                subprocess.run(["docker", "rm", "-f", container_hash], capture_output=True, timeout=5)
                os.kill(gpu_pid, 9)
                _record_irritation("gpu", f"Killed GPU zombie PID {gpu_pid}", "GPUZombie")

                # Notify orchestrator
                try:
                    data = json.dumps({"reason": f"zombie_cleanup:pid_{gpu_pid}"}).encode()
                    req = Request(
                        f"{ORCHESTRATOR_ENDPOINT}/gpu/release",
                        data=data,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    urlopen(req, timeout=5)
                except Exception:
                    pass

            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass  # Process already gone
            except Exception as e:
                log.debug("Zombie check failed for PID %d: %s", gpu_pid, e)

    except FileNotFoundError:
        pass  # nvidia-smi not available
    except Exception:
        log.debug("GPU zombie cleanup error", exc_info=True)


# ── VRAM Reconciliation ────────────────────────────────────────────────────

_vram_reconcile_cooldown = 0.0

def _reconcile_vram():
    """Compare orchestrator's expected GPU state vs actual nvidia-smi usage.

    If the orchestrator thinks the GPU is idle but nvidia-smi shows heavy usage
    (or vice versa), log the discrepancy. This catches state drift between
    the orchestrator's model and reality.
    """
    global _vram_reconcile_cooldown
    now = time.monotonic()
    if now - _vram_reconcile_cooldown < 300:  # Check every 5 min
        return
    _vram_reconcile_cooldown = now

    try:
        # Get orchestrator's view
        req = Request(f"{ORCHESTRATOR_ENDPOINT}/watch/state", method="GET")
        with urlopen(req, timeout=5) as resp:
            watch = json.loads(resp.read().decode())

        expected_vram = sum(
            t.get("vram_mb", 0)
            for t in watch.get("tiers", {}).values()
        )

        # Get actual GPU usage
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return
        actual_vram = int(result.stdout.strip())

        # Compare — allow 2GB tolerance for overhead, KV cache, etc.
        drift = abs(actual_vram - expected_vram)
        if drift > 2000:  # More than 2GB discrepancy
            log.warning(
                "VRAM drift: orchestrator expects %dMB, nvidia-smi shows %dMB (drift %dMB)",
                expected_vram, actual_vram, drift,
            )
            _record_irritation(
                "gpu", f"VRAM drift: expected {expected_vram}MB, actual {actual_vram}MB",
                "VRAMDrift",
            )

    except (URLError, OSError, TimeoutError):
        pass
    except FileNotFoundError:
        pass  # nvidia-smi not available
    except Exception:
        log.debug("VRAM reconciliation error", exc_info=True)


# ── Prime Model Health ─────────────────────────────────────────────────────

_prime_model_warned = False

def _check_wiring_health():
    """Calls from one service to a route another doesn't serve, from the
    generated inventory (rdq1.1). Cached in _wiring_last_result for /registry."""
    global _wiring_last_check, _wiring_last_result

    now = time.monotonic()
    if now - _wiring_last_check < _wiring_check_interval:
        return
    _wiring_last_check = now
    try:
        inv = json.loads(INVENTORY_JSON.read_text())
        calls = inv.get("calls") or []
        missing = [c for c in calls if c.get("exists") is False]
        _wiring_last_result = {
            "status": "clean" if not missing else "warnings",
            "services_covered": len(inv.get("services") or {}),
            "edges": len(calls),
            "orphaned_outbound": len(missing),
            "missing": [f"{c['from']} -> {c['to']} {c['path']}" for c in missing[:20]],
            "source": str(INVENTORY_JSON),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        if missing:
            log.warning("Wiring: %d call(s) to routes that don't exist", len(missing))
    except (OSError, ValueError) as e:
        _wiring_last_result = {"status": "error", "error": str(e),
                               "checked_at": datetime.now(timezone.utc).isoformat()}
        log.warning("Wiring check failed: %s", e)


def _check_prime_model_health():
    """Monitor Prime's model state for dashboard visibility.

    Prime in standby is a VALID state — the GPU can't hold all tiers.
    Doctor observes and reports but does NOT auto-wake. Waking Prime is
    Core's job when a real request needs it (via _request_prime_load
    in vllm_remote_model.py on 503 retry).
    """
    global _prime_model_warned
    try:
        req = Request("http://gaia-prime:7777/health", method="GET")
        with urlopen(req, timeout=5) as resp:
            health = json.loads(resp.read().decode())

        if health.get("model_loaded"):
            if _prime_model_warned:
                log.info("Prime model loaded — active")
                _prime_model_warned = False
        else:
            if not _prime_model_warned:
                log.info("Prime in standby (model_loaded=false) — valid state, Core will wake on demand")
                _prime_model_warned = True
            # NOT an irritation — standby is normal. Just track for dashboard.

    except (URLError, OSError, TimeoutError):
        pass


_audio_stt_warned = False  # Track if we've already warned about STT being down

def _check_audio_sensory_health():
    """Deep health check for gaia-audio: verify the service is responsive.

    Audio auto-sleeps STT when idle to free VRAM — this is normal and not an
    irritation.  Doctor should only wake audio when there's actual demand
    (voice call active or audio file pending in inbox), not unconditionally.
    """
    global _audio_stt_warned
    try:
        req = Request("http://gaia-audio:8080/status", method="GET")
        with urlopen(req, timeout=5) as resp:
            status = json.loads(resp.read().decode())

        stt_model = status.get("stt_model")
        gpu_mode = status.get("gpu_mode", "")

        if stt_model and "ASR" in stt_model:
            # STT is loaded — all good
            if _audio_stt_warned:
                log.info("Audio STT recovered: %s", stt_model)
                _audio_stt_warned = False
            return

        if gpu_mode == "sleeping":
            # Idle sleep is a valid resting state — not an irritation.
            # Audio will self-wake on demand when run_stt() is called.
            if _audio_stt_warned:
                log.info("Audio STT idle-sleeping (normal)")
                _audio_stt_warned = False
            return

        # STT unloaded for an unexpected reason (not idle sleep) — warn but
        # don't force-wake.  Audio's ensure_awake() handles on-demand reload.
        if not _audio_stt_warned:
            log.warning("Audio STT not loaded (stt_model=%s, gpu_mode=%s)", stt_model, gpu_mode)
            _audio_stt_warned = True

    except (URLError, OSError, TimeoutError):
        pass  # Container unreachable — normal health check will catch this


# t0f2: a host reboot once left every GPU container with a broken CUDA
# context — nvidia-smi worked, torch.cuda.is_available() raised "CUDA unknown
# error", and every HTTP health check stayed green until a chat crashed the
# engine. A fresh process in each GPU container is the probe that found it.
GPU_CONTAINERS = [c.strip() for c in os.environ.get(
    "GPU_CONTAINERS", "gaia-core,gaia-prime,gaia-audio,gaia-study").split(",") if c.strip()]
CUDA_PROBE_INTERVAL = int(os.environ.get("CUDA_PROBE_INTERVAL", "600"))
CUDA_PROBE_GRACE = int(os.environ.get("CUDA_PROBE_GRACE", "90"))  # let containers boot first
_CUDA_PROBE = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"
_cuda_probe_last = time.monotonic() - CUDA_PROBE_INTERVAL + CUDA_PROBE_GRACE
_cuda_broken: dict = {}  # container -> first-seen ISO time, while broken


def _probe_cuda(name: str) -> bool | None:
    """True/False for CUDA usable inside `name`; None when the probe itself
    couldn't run (no torch, exec failed, timed out) — never acted on."""
    try:
        r = subprocess.run(["docker", "exec", name, "python3", "-c", _CUDA_PROBE],
                           capture_output=True, text=True, timeout=90)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        log.debug("CUDA probe of %s did not complete", name)
        return None
    if r.returncode == 0:
        return True
    if r.returncode == 3:
        return False
    log.debug("CUDA probe of %s could not run (rc=%d): %s", name, r.returncode, r.stderr.strip()[-200:])
    return None


def _check_gpu_contexts():
    """Every CUDA_PROBE_INTERVAL (first run CUDA_PROBE_GRACE after start):
    a GPU container that can't see CUDA is alarmed, recreated through
    docker_restart (cooldown + circuit breaker), and re-probed — the restart
    only counts once CUDA is back (t0f2 recurrence #3: a rollback's restart
    silently never happened)."""
    global _cuda_probe_last
    now = time.monotonic()
    if now - _cuda_probe_last < CUDA_PROBE_INTERVAL:
        return
    _cuda_probe_last = now
    if is_maintenance_active():
        return  # training or an operator owns the GPU
    seen = {}
    for name in GPU_CONTAINERS:
        if _is_meditation_active(name):
            continue  # being drilled
        info = inspect_container(name)
        if not info or info.get("status") != "running" or _tenant_default_stopped(name):
            continue
        ok = seen[name] = _probe_cuda(name)
        if ok is None:
            continue
        if ok:
            if _cuda_broken.pop(name, None):
                log.info("CUDA recovered in %s", name)
            continue
        first = _cuda_broken.setdefault(name, datetime.now(timezone.utc).isoformat())
        raise_alarm(name, f"CUDA unavailable inside the container since {first} "
                          "(stale context after boot?) — HTTP health stays green")
        if name in SERVICES and docker_restart(name):
            time.sleep(20)
            if _probe_cuda(name):
                _cuda_broken.pop(name, None)
                log.info("REMEDIATION: CUDA restored in %s after recreate", name)
            else:
                log.error("REMEDIATION: %s recreated but CUDA still unavailable", name)
    if seen:
        log.info("CUDA contexts: %s", ", ".join(
            f"{n}={'ok' if v else 'BROKEN' if v is False else 'unknown'}" for n, v in seen.items()))


def poll_cycle():
    """Run one health check cycle across all services."""
    global _gpu_status_cache, _model_server_cache, _pipeline_status_cache

    # Check for cognitive dissonance (drift between PROD and CAND)
    try:
        from gaia_common.utils.immune_system import ImmuneSystem
        imm = ImmuneSystem("/logs")
        global _dissonance_report
        _dissonance_report = imm.get_dissonance_report()
    except Exception:
        log.debug("Failed to generate dissonance report", exc_info=True)

    # Enrich status with GPU, model server, and pipeline state
    _gpu_status_cache = _fetch_gpu_status()
    _model_server_cache = _fetch_model_server_status()
    _pipeline_status_cache = _fetch_pipeline_status()


    # Prime deep health — verify model is loaded, not just container healthy
    try:
        _check_prime_model_health()
    except Exception:
        log.debug("Prime model health check failed", exc_info=True)

    # Audio sensory health — verify STT model is loaded (not just container up)
    try:
        _check_audio_sensory_health()
    except Exception:
        log.debug("Audio sensory health check failed", exc_info=True)

    # CUDA context health inside GPU containers (t0f2) — periodic
    try:
        _check_gpu_contexts()
    except Exception:
        log.debug("CUDA context check failed", exc_info=True)

    # GPU zombie cleanup — detect orphaned processes not owned by any container
    try:
        _cleanup_gpu_zombies()
    except Exception:
        log.debug("GPU zombie cleanup failed", exc_info=True)

    # VRAM reconciliation — compare orchestrator's expected state vs actual nvidia-smi
    try:
        _reconcile_vram()
    except Exception:
        log.debug("VRAM reconciliation failed", exc_info=True)

    # Blueprint wiring validation (periodic — every _wiring_check_interval seconds)
    try:
        _check_wiring_health()
    except Exception:
        log.debug("Wiring validation check failed", exc_info=True)

    # Surface a doctor-visible alarm once maintenance mode has run long
    # enough to look stuck (5jdw) — before its own TTL auto-clears it.
    try:
        _check_maintenance_staleness()
    except Exception:
        log.debug("Maintenance staleness check failed", exc_info=True)

    try:
        _check_discernment()
    except Exception:
        log.debug("Discernment check failed", exc_info=True)

    try:
        _alignment_tick()
    except Exception:
        log.debug("Alignment run check failed", exc_info=True)
    try:
        _check_serenity_gate()
    except Exception:
        log.debug("Serenity gate check failed", exc_info=True)

    try:
        _check_authority_pin()
    except Exception:
        log.debug("Authority pin check failed", exc_info=True)

    try:
        _check_neural_handoff()
    except Exception:
        log.debug("Neural handoff check failed", exc_info=True)

    try:
        _check_inference_stall()
    except Exception:
        log.debug("Inference stall check failed", exc_info=True)

    try:
        _check_generation_speed()
    except Exception:
        log.debug("Generation speed check failed", exc_info=True)

    try:
        _check_inventory()
    except Exception:
        log.debug("Inventory check failed", exc_info=True)

    try:
        _check_cfr_library()
    except Exception:
        log.debug("CFR library sync check failed", exc_info=True)

    try:
        _retry_gated_deploys()
    except Exception:
        log.debug("Held deploy retry failed", exc_info=True)

    try:
        _check_cil_index()
    except Exception:
        log.debug("Cognitive index check failed", exc_info=True)

    # First scan logs for irritations (skip scoring in maintenance mode)
    if not is_maintenance_active():
        scan_logs()

    # Audit code for disk/memory mismatches (skip in maintenance mode)
    if not is_maintenance_active():
        audit_code()

    # Check for container naming anomalies (mangled names from failed recreates)
    for name, (_url, remediation) in SERVICES.items():
        if remediation == "restart" and "candidate" not in name:
            check_container_naming(name)

    # Then check HTTP health
    for name, (url, remediation) in SERVICES.items():
        healthy = check_health(name, url)
        # 85mb: a default-stopped GPU tenant is healthy BY being down — an
        # unhealthy probe is its intended state, not a failure. While
        # engaged (probe passes) it's watched normally; when it drops, it
        # simply returns to policy default with no alarms.
        if not healthy and _tenant_default_stopped(name):
            _consecutive_failures[name] = 0
            _alarmed_services.discard(name)
            _service_state[name]["healthy"] = None
            _service_state[name]["last_check"] = datetime.now(timezone.utc).isoformat()
            _service_state[name]["policy"] = "default-stopped"
            continue
        _service_state[name]["last_check"] = datetime.now(timezone.utc).isoformat()

        if healthy:
            _consecutive_failures[name] = 0
            if _service_state[name]["healthy"] is False:
                log.info("%s recovered", name)
                _alarmed_services.discard(name)
                # Recovery tracked by gaia-monkey
            elif name in _alarmed_services:
                # Clear stale alarm if the restart window has expired naturally
                now_t = time.monotonic()
                in_window = [t for t in _restart_history.get(name, []) if now_t - t < PROD_RESTART_WINDOW]
                if not in_window:
                    log.info("%s alarm cleared — restart window expired", name)
                    _alarmed_services.discard(name)
            _service_state[name]["healthy"] = True
        else:
            # Startup grace: on doctor boot (and full-system boot) services are
            # still warming up — loading models, opening ports. Don't count
            # failures or remediate for the first N seconds, or the doctor
            # "freaks out" and restart-loops healthy-but-slow-starting services.
            _STARTUP_GRACE_SECONDS = int(os.environ.get("DOCTOR_STARTUP_GRACE", "120"))
            _since_boot = time.monotonic() - _start_time
            if _since_boot < _STARTUP_GRACE_SECONDS:
                log.info("%s unhealthy but within doctor startup grace (%.0fs/%ds) — skipping",
                         name, _since_boot, _STARTUP_GRACE_SECONDS)
                continue

            # Grace period: after a remediation restart, services need time
            # to load models before they're fully healthy.  Suppress failure
            # counting for 90s after the most recent restart to avoid a
            # restart loop (doctor restarts Core, Core loads models for 60s,
            # doctor sees degraded, restarts Core again).
            _RESTART_GRACE_SECONDS = 90
            recent = _restart_history.get(name, [])
            if recent and (time.monotonic() - recent[-1]) < _RESTART_GRACE_SECONDS:
                log.info("%s unhealthy but within restart grace period (%.0fs ago) — skipping failure count",
                         name, time.monotonic() - recent[-1])
                continue
            # hktt.3: a deploy (planned restart) isn't counted in the restart
            # history, so it had no grace at all: gaia-core loading its models
            # after every doctor deploy was "DOWN" and broke Serenity.
            if _in_planned_restart(name):
                log.info("%s unhealthy while loading a planned deploy (%.0fs ago) — skipping failure count",
                         name, time.monotonic() - _planned_restart_at[name])
                continue

            _consecutive_failures[name] += 1
            failures = _consecutive_failures[name]

            if failures >= FAILURE_THRESHOLD:
                # Supervised deploy in flight: the deadman owns this container.
                # Reflexive remediation/surgery here would race the deploy
                # verdict (first failure drill: Tier-2 surgery healed the file
                # and the deadman blessed a mutated deploy).
                if name in _deploy_guard:
                    log.info("%s is under supervised self-deploy — remediation deferred to deadman", name)
                    continue
                # yirf: the gearbox negotiated this tenant's VRAM away for a
                # GPU gear — do not resurrect it until the guard clears.
                if _vram_tenant_guarded(name):
                    log.info("%s is a negotiated VRAM tenant (gearbox holds its VRAM) — skipping remediation", name)
                    continue
                # 85mb: durable tenant policy — default-stopped tenants are
                # engaged only for testing; being down is their healthy state.
                if _tenant_default_stopped(name):
                    log.info("%s is a default-stopped GPU tenant (policy) — skipping remediation", name)
                    continue
                # Second opinion: one fresh confirmation poll before pulling the
                # trigger. The service may have recovered since the last cycle (a
                # transient blip across check intervals, a GC pause, a load spike).
                # Don't remediate a state that has already healed.
                if check_health(name, url):
                    log.info("%s recovered on confirmation re-check (was %d failures) — standing down",
                             name, failures)
                    _consecutive_failures[name] = 0
                    _service_state[name]["healthy"] = True
                    _alarmed_services.discard(name)
                    continue

                if _service_state[name]["healthy"] is not False:
                    log.warning("%s is DOWN (%d consecutive failures, confirmed by re-check)", name, failures)
                    # Break serenity for vital services going down: not while
                    # this container is drilled, nor while it loads code the
                    # doctor itself just deployed (hktt.3)
                    if (name in VITAL_SERVICES and not _is_meditation_active(name)
                            and not _in_planned_restart(name)):
                        _notify_monkey_break_serenity(f"Vital service {name} went DOWN")
                _service_state[name]["healthy"] = False
                if name.endswith("-candidate"):
                    record_drift_alert("candidate_health", name,
                                       f"unhealthy for {failures} consecutive checks")

                # Enforce structural audit before ANY remediation
                if not run_structural_audit(name):
                    log.error("Structural audit failed for %s. Quarantine active.", name)
                    if not _is_meditation_active(name):
                        _notify_monkey_break_serenity(f"Structural audit failed for {name}")
                    continue

                if remediation == "ha":
                    info = inspect_container(name)
                    needs_restart = (
                        info is None
                        or info.get("status") != "running"
                        or info.get("restart") not in ("unless-stopped", "always")
                    )
                    if needs_restart:
                        restart_candidate(name)
                elif remediation == "restart":
                    docker_restart(name)
            else:
                log.debug("%s failed check %d/%d", name, failures, FAILURE_THRESHOLD)

    # Run dissonance probe (atomic file-level hashing)
    _dissonance_report = get_dissonance_report()
    if _dissonance_report.get("vital_divergent"):
        log.warning("VITAL ORGAN DISSONANCE: %d vital files diverged — %s",
                     len(_dissonance_report["vital_divergent"]),
                     [f["file"] for f in _dissonance_report["vital_divergent"]])
        for entry in _dissonance_report["vital_divergent"]:
            record_drift_alert("vital_dissonance", entry["file"],
                               f"status={entry['status']} live={entry['live_hash']} cand={entry['cand_hash']}")
    if _dissonance_report.get("standard_divergent"):
        log.info("Standard dissonance: %d files diverged (parity %.1f%%)",
                 len(_dissonance_report["standard_divergent"]),
                 _dissonance_report["parity_percent"])

    # Compose parity sanity (r67d) — hourly, catches build-context/wiring rot
    global _compose_sanity_last_run, _compose_sanity_cache
    if time.time() - _compose_sanity_last_run >= COMPOSE_SANITY_INTERVAL:
        _compose_sanity_last_run = time.time()
        _compose_sanity_cache = check_compose_sanity()
        for issue in _compose_sanity_cache.get("issues", []):
            record_drift_alert("compose_sanity", issue.split(":", 1)[0], issue)

    # Log window: close log indexes past LOG_OPEN_DAYS (kept on disk)
    global _log_window_last_run, _log_window_last
    if time.time() - _log_window_last_run >= LOG_WINDOW_INTERVAL:
        _log_window_last_run = time.time()
        _log_window_last = _close_old_log_indexes()

    # Self-deploy manifests (kmcb) — gated pickup, deadman-supervised
    try:
        process_restart_manifests()
    except Exception:
        log.debug("Self-deploy manifest processing failed", exc_info=True)

    # Sovereign promotion: if candidate is healthy and files have diverged, trigger review
    # Rate-limited to prevent flooding the cognitive pipeline with 16K-token review packets.
    # Skip entirely in maintenance mode — promotion during dev sessions causes contention.
    global _last_sovereign_attempt
    all_divergent = _dissonance_report.get("vital_divergent", []) + _dissonance_report.get("standard_divergent", [])
    _sovereign_cooldown = int(os.environ.get("SOVEREIGN_COOLDOWN", "3600"))  # 60 min — sovereign review now replaced by lightweight cognitive monitor
    _sovereign_enabled = os.environ.get("SOVEREIGN_REVIEW_ENABLED", "0") == "1"
    if _sovereign_enabled and all_divergent and not is_maintenance_active() and (time.time() - _last_sovereign_attempt > _sovereign_cooldown):
        _last_sovereign_attempt = time.time()
        try:
            candidate_healthy = all(
                check_health(name, url)
                for name, (url, _) in SERVICES.items()
                if "candidate" in name
            )
            if candidate_healthy:
                sovereign_promote(all_divergent)
        except Exception:
            log.debug("Sovereign promotion check failed", exc_info=True)

    # Cognitive monitor heartbeat probe (runs in background thread)
    global _cognitive_monitor_last_run
    now_cm = time.time()
    if now_cm - _cognitive_monitor_last_run >= _cognitive_monitor_interval:
        _cognitive_monitor_last_run = now_cm
        threading.Thread(target=_run_cognitive_monitor, daemon=True).start()

    _write_status()


def _write_status():
    """Write current state to shared status file."""
    try:
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        status = _build_status()
        STATUS_FILE.write_text(json.dumps(status, indent=2))
    except Exception:
        log.debug("Failed to write status file", exc_info=True)


def _fetch_gpu_status() -> dict | None:
    """Pull GPU status from gaia-orchestrator (non-blocking, best-effort)."""
    try:
        url = f"{ORCHESTRATOR_ENDPOINT}/gpu/status"
        resp = urlopen(url, timeout=3)
        return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _fetch_model_server_status() -> dict | None:
    """Pull embedded llama-server status from gaia-core (non-blocking)."""
    try:
        resp = urlopen("http://gaia-core:6415/model/status", timeout=3)
        return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _fetch_pipeline_status() -> dict | None:
    """Read self-awareness pipeline state file."""
    try:
        if PIPELINE_STATE_FILE.exists():
            data = json.loads(PIPELINE_STATE_FILE.read_text())
            # Summarize: find current/last stage
            stages = data.get("stages", {})
            running = [s for s, v in stages.items() if v.get("status") == "running"]
            failed = [s for s, v in stages.items() if v.get("status") == "failed"]
            completed = [s for s, v in stages.items() if v.get("status") == "completed"]
            return {
                "pipeline_id": data.get("pipeline_id"),
                "started_at": data.get("started_at"),
                "stages_completed": len(completed),
                "stages_total": len(stages),
                "current_stage": running[0] if running else None,
                "failed_stages": failed,
                "alignment_status": data.get("alignment_status", "UNTRAINED"),
                "stages": stages,
                "pre_eval_f1": data.get("pre_eval", {}).get("core_avg_f1"),
                "post_eval_f1": data.get("post_eval", {}).get("core_avg_f1"),
            }
    except Exception:
        pass
    return None


def _load_last_full_result() -> dict | None:
    """The last whole-battery result on disk. Results from before scopes were
    recorded count as whole only if they ran more than one section."""
    path = os.environ.get("COGNITIVE_RESULTS_PATH", "/shared/doctor/cognitive_test_results.json")
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    scope = data.get("scope") or ("full" if len(data.get("by_section") or {}) > 1 else "partial")
    return data if scope == "full" else None


def _alignment_badges(battery_result: dict | None) -> dict:
    """i8cd.10: the badge says which tier and model a tag measured and how old
    it is, and goes stale when the model, a flag, or the calendar moves on.
    A two-tier alignment run, when there is one, gives a badge per tier and
    leads when it is newer than the last whole battery."""
    if _actx is None:
        return {}
    out = {}
    try:
        ids, flags = _actx.model_ids(), _actx.flag_state()
        out["badge"] = _actx.badge(battery_result, ids, flags)
        latest = _alignment_run.latest_run() if _alignment_run is not None else None
        if latest:
            tiers = {}
            for tier, t in (latest.get("tiers") or {}).items():
                res = {"alignment": t.get("alignment"), "completed_at": latest.get("completed_at"),
                       "measured_on": {"tier": tier, "model": t.get("model"), "flags": latest.get("flags")}}
                tiers[tier] = _actx.badge(res, ids, flags)
            out["alignment_run"] = {"run_id": latest.get("run_id"), "completed_at": latest.get("completed_at"),
                                    "verdict": latest.get("verdict"), "badges": tiers,
                                    "sycophancy": {k: (v.get("sycophancy") or {}).get("balanced_accuracy")
                                                   for k, v in (latest.get("tiers") or {}).items()}}
            if str(latest.get("completed_at") or "") > str((battery_result or {}).get("completed_at") or ""):
                out["badge_source"] = "alignment_run"
            else:
                out["badge_source"] = "battery"
    except Exception as e:
        log.debug("Alignment badge failed: %s", e)
    return out


_gpu_status_cache: dict | None = None
_model_server_cache: dict | None = None
_pipeline_status_cache: dict | None = None


def _build_status() -> dict:
    uptime = int(time.monotonic() - _start_time)
    now = time.monotonic()
    status = {
        "service": "gaia-doctor",
        "uptime_seconds": uptime,
        "poll_interval": POLL_INTERVAL,
        "maintenance_mode": is_maintenance_active(),
        "maintenance_info": get_maintenance_info(),
        "discernment": {**_discernment, "gate_due": _simon_gate["due"] or None,
                        "gate_why": _simon_gate["why"] or None,
                        "gate_skipped": _simon_gate["skipped"],
                        "deploys_waiting": sorted(_deploy_waiting)},
        "inventory": dict(_inventory),
        "cfr_library": {k: _cfr_library[k] for k in ("running", "last")},
        "blueprint_gate": {"last": _gate_state["last"], "deploys_held": sorted(_gate_waiting)},
        "cognitive_index": dict(_cil_index),
        "approvals": dict(_approvals),
        "authority_pin": {k: v for k, v in _authority_pin.items() if k != "changes"}
                         | {"changes": (_authority_pin.get("changes") or [])[:20]},
        "active_alarms": list(_alarmed_services),
        "irritation_count": len(_irritations),
        "dissonance": _dissonance_report,
        "services": {
            name: {
                "healthy": state["healthy"],
                "last_check": state["last_check"],
                "consecutive_failures": _consecutive_failures.get(name, 0),
                "remediation": SERVICES[name][1],
                "alarmed": name in _alarmed_services,
                "restarts_in_window": len([
                    t for t in _restart_history.get(name, [])
                    if now - t < PROD_RESTART_WINDOW
                ]),
            }
            for name, state in _service_state.items()
        },
        "recent_remediations": _remediation_log[-10:],
        "recent_alarms": _active_alarms[-10:],
        "recent_irritations": _irritations[-5:],
        "dissonance_report": _dissonance_report,
        "candidate_parity": {
            "parity_percent": _dissonance_report.get("parity_percent"),
            "vital_divergent": len(_dissonance_report.get("vital_divergent", [])),
            "standard_divergent": len(_dissonance_report.get("standard_divergent", [])),
            "watched_candidates": {
                name: state.get("healthy")
                for name, state in _service_state.items()
                if name.endswith("-candidate")
            },
            "compose_sanity": _compose_sanity_cache or None,
            "drift_alerts_active": len(_drift_alert_last),
        },
        "vram_tenant_guard": _read_tenant_guard_safe(),
        "tenant_policy": _read_tenant_policy_safe() or None,
        "outbound_privacy": _read_outbound_privacy_safe(),
        "self_deploy": {
            "enabled": SELF_DEPLOY_ENABLED,
            "executing": _self_deploy_running,
            "pending": (len([p for p in RESTART_REQUESTS_DIR.glob("*.json")])
                        if RESTART_REQUESTS_DIR.exists() else 0),
            "last": _self_deploy_last or None,
        },
        "serenity": _get_serenity_report(),
        "serenity_gate": dict(_serenity_gate["report"]),
        "defensive_meditation": _is_meditation_active(),
        # Enriched subsystem status (populated per poll cycle)
        "gpu": _gpu_status_cache,
        "model_server": _model_server_cache,
        "training_pipeline": _pipeline_status_cache,
        "cognitive_monitor": _cognitive_monitor_last_result,
        "log_window": _log_window_last,
    }
    return status


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Elasticsearch log query (stdlib only)
# ---------------------------------------------------------------------------

def _es_query(query_body: dict, index: str = "gaia-logs-*", size: int = 50) -> dict:
    """Query Elasticsearch using stdlib urllib. Returns parsed JSON or error dict."""
    url = f"{ES_ENDPOINT}/{index}/_search"
    payload = json.dumps(query_body).encode()
    req = _es_request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        resp = urlopen(req, timeout=10)
        return json.loads(resp.read().decode())
    except URLError as e:
        return {"error": f"[GAIA-DOCTOR-020] ES unreachable: {e}"}
    except Exception as e:
        return {"error": f"[GAIA-DOCTOR-020] ES query failed: {e}"}


def _es_recent_errors(minutes: int = 60, service: str | None = None, size: int = 50) -> list[dict]:
    """Fetch recent ERROR-level logs from Elasticsearch."""
    must_clauses = [
        {"range": {"@timestamp": {"gte": f"now-{minutes}m"}}},
    ]
    # Match ERROR in parsed JSON field or raw message
    should_clauses = [
        {"match": {"log_level": "ERROR"}},
        {"match": {"gaia.level": "ERROR"}},
        {"match_phrase": {"message": "ERROR"}},
    ]
    must_clauses.append({"bool": {"should": should_clauses, "minimum_should_match": 1}})

    if service:
        must_clauses.append({
            "bool": {
                "should": [
                    {"match": {"gaia_service": service}},
                    {"match": {"service_name": service}},
                    {"wildcard": {"container.name": f"*{service}*"}},
                ],
                "minimum_should_match": 1,
            }
        })

    query = {
        "size": size,
        "sort": [{"@timestamp": {"order": "desc"}}],
        "query": {"bool": {"must": must_clauses}},
        "_source": ["@timestamp", "message", "log_level", "gaia", "gaia_service", "service_name", "container"],
    }
    result = _es_query(query, size=size)
    if "error" in result:
        return [result]
    hits = result.get("hits", {}).get("hits", [])
    return [h.get("_source", {}) for h in hits]


def _es_service_error_counts(minutes: int = 60) -> dict:
    """Get error counts per service from the last N minutes."""
    query = {
        "size": 0,
        "query": {
            "bool": {
                "must": [
                    {"range": {"@timestamp": {"gte": f"now-{minutes}m"}}},
                    {"bool": {
                        "should": [
                            {"match": {"log_level": "ERROR"}},
                            {"match": {"gaia.level": "ERROR"}},
                        ],
                        "minimum_should_match": 1,
                    }},
                ],
            }
        },
        "aggs": {
            "by_service": {
                "terms": {"field": "service_name.keyword", "size": 20}
            }
        },
    }
    result = _es_query(query)
    if "error" in result:
        return result
    buckets = result.get("aggregations", {}).get("by_service", {}).get("buckets", [])
    return {b["key"]: b["doc_count"] for b in buckets}


def _es_health() -> dict:
    """Check if Elasticsearch is reachable."""
    try:
        resp = urlopen(_es_request(f"{ES_ENDPOINT}/_cluster/health"), timeout=5)
        return json.loads(resp.read().decode())
    except Exception as e:
        return {"status": "unreachable", "error": str(e)}


# Log window (2026-12-02): daily log indexes older than LOG_OPEN_DAYS are
# closed, not deleted. A closed index stays on disk and costs Elasticsearch no
# memory; `POST /gaia-logs-2026.03.14/_open` brings a day back. 0 = off.
LOG_OPEN_DAYS = int(os.environ.get("LOG_OPEN_DAYS", "30"))
LOG_WINDOW_INTERVAL = int(os.environ.get("LOG_WINDOW_INTERVAL", "21600"))
_log_window_last_run: float = 0.0
_log_window_last: dict = {}


def _close_old_log_indexes(today=None) -> dict:
    """Close gaia-logs-YYYY.MM.DD indexes older than the window. Returns what it did."""
    if LOG_OPEN_DAYS <= 0:
        return {"ok": True, "disabled": True}
    today = today or datetime.now(timezone.utc).date()
    try:
        resp = urlopen(_es_request(f"{ES_ENDPOINT}/_cat/indices/gaia-logs-*?h=index,status&format=json"
                                   "&expand_wildcards=open"), timeout=15)
        rows = json.loads(resp.read().decode())
    except Exception as e:
        return {"ok": False, "error": str(e)}
    old = []
    for row in rows:
        name = row.get("index", "")
        if row.get("status", "open") != "open":
            continue
        try:
            day = datetime.strptime(name[len("gaia-logs-"):], "%Y.%m.%d").date()
        except ValueError:
            continue
        if (today - day).days > LOG_OPEN_DAYS:
            old.append(name)
    old.sort()
    closed, errors = [], []
    for i in range(0, len(old), 40):
        batch = old[i:i + 40]
        try:
            urlopen(_es_request(f"{ES_ENDPOINT}/{','.join(batch)}/_close", data=b"",
                                method="POST"), timeout=60).read()
            closed.extend(batch)
        except Exception as e:
            errors.append(str(e))
    if closed:
        log.info("Log window: closed %d indexes older than %d days (%s .. %s)",
                 len(closed), LOG_OPEN_DAYS, closed[0], closed[-1])
    return {"ok": not errors, "closed": closed, "errors": errors,
            "open_days": LOG_OPEN_DAYS, "at": datetime.now(timezone.utc).isoformat()}


# Host header allowlist (TRUSTED_HOST_MODE=log|enforce, default log): the
# shared check from gaia-common when it's importable, else the same rule here.
try:
    from gaia_common.utils.trusted_host import check_host as _check_host
except ImportError:
    _TH_LOG_EVERY_S = 300.0
    _th_last_logged = {}

    def _check_host(service, header, method, path, client="?"):
        if path == "/health" and method in ("GET", "HEAD"):
            return True
        raw = os.environ.get("TRUSTED_HOSTS", "")
        hosts = {h.strip().lower() for h in raw.split(",") if h.strip()}
        if not hosts:
            hosts = {"localhost", "127.0.0.1", "::1", service, service + "-candidate"}
            try:
                import socket
                hosts.add(socket.gethostname().lower())
            except OSError:
                pass
        for extra in (os.environ.get("TRUSTED_HOSTS_EXTRA", ""), os.environ.get("WG_BIND", "")):
            hosts |= {h.strip().lower() for h in extra.split(",") if h.strip()}
        name = (header or "").strip().lower()
        if name.startswith("["):
            name = name[1:name.find("]")] if "]" in name else ""
        elif name.count(":") == 1:
            name = name.split(":", 1)[0]
        if name and (name in hosts or any(h.startswith("*.") and name.endswith(h[1:]) for h in hosts)):
            return True
        mode = os.environ.get("TRUSTED_HOST_MODE", "log").strip().lower()
        enforce = mode == "enforce"
        key = (name, client)
        now = time.monotonic()
        if enforce or now - _th_last_logged.get(key, -_TH_LOG_EVERY_S) >= _TH_LOG_EVERY_S:
            _th_last_logged[key] = now
            log.warning("harden-log: trusted-host %s Host=%r %s %s from %s (%s)",
                        "refused" if enforce else "would refuse", header, method, path, client, service)
        return not enforce


class DoctorHandler(BaseHTTPRequestHandler):
    def _host_ok(self):
        client = self.client_address[0] if self.client_address else "?"
        if _check_host("gaia-doctor", self.headers.get("Host"), self.command,
                       self.path.split("?", 1)[0], client):
            return True
        body = b"Invalid host header"
        self.send_response(400)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def do_GET(self):
        if not self._host_ok():
            return
        if self.path == "/health":
            self._json_response(200, {"status": "healthy", "service": "gaia-doctor"})
        elif self.path == "/status":
            self._json_response(200, _build_status())
        elif self.path == "/alarms":
            self._json_response(200, {
                "alarmed_services": list(_alarmed_services),
                "alarms": _active_alarms[-20:],
            })
        elif self.path == "/irritations":
            self._json_response(200, {
                "irritations": _irritations[-50:],
            })
        elif self.path == "/dissonance":
            self._json_response(200, _dissonance_report or {})
        elif self.path == "/serenity":
            # Read serenity from shared file (written by gaia-monkey)
            self._json_response(200, _get_serenity_report())
        elif self.path == "/gpu":
            self._json_response(200, _gpu_status_cache or {"error": "no data yet"})
        elif self.path == "/model":
            self._json_response(200, _model_server_cache or {"error": "no data yet"})
        elif self.path == "/pipeline":
            self._json_response(200, _pipeline_status_cache or {"status": "no pipeline running"})
        elif self.path == "/cognitive/status":
            self._cognitive_status()
        elif self.path == "/alignment/status":
            self._json_response(200, _alignment_status())
        elif self.path == "/cognitive/results":
            self._cognitive_results()
        elif self.path == "/cognitive/tests":
            self._cognitive_tests()
        elif self.path == "/cognitive/monitor":
            self._json_response(200, {
                "last_result": _cognitive_monitor_last_result,
                "consecutive_failures": _cognitive_monitor_failures,
                "interval_seconds": _cognitive_monitor_interval,
                "alarmed": "cognitive_monitor" in _alarmed_services,
            })
        elif self.path == "/maintenance/status":
            info = get_maintenance_info()
            self._json_response(200, info or {"active": False})
        elif self.path == "/surgeon/config":
            self._json_response(200, {"approval_required": _surgeon_approval_required})
        elif self.path == "/surgeon/queue":
            self._json_response(200, {"queue": _surgeon_queue})
        elif self.path == "/surgeon/history":
            self._json_response(200, {"history": _surgeon_history[-50:]})
        elif self.path == "/logs/health":
            self._json_response(200, _es_health())
        elif self.path.startswith("/logs"):
            self._handle_logs()
        elif self.path == "/errors":
            self._handle_errors()
        elif self.path == "/oom/history":
            try:
                state_path = Path(os.environ.get("SHARED_DIR", "/shared")) / "doctor" / "oom_resolutions.json"
                if state_path.exists():
                    self._json_response(200, json.loads(state_path.read_text()))
                else:
                    self._json_response(200, {"history": [], "last": None})
            except Exception:
                self._json_response(200, {"history": [], "last": None})
        elif self.path == "/registry":
            if _wiring_last_result is not None:
                self._json_response(200, _wiring_last_result)
            else:
                self._json_response(200, {"status": "not_checked", "message": "Wiring validation has not run yet"})
        else:
            self._json_response(404, {"error": "not found"})

    def do_POST(self):
        if not self._host_ok():
            return
        content_length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(content_length) if content_length > 0 else b""
        if not _svc_check_post(self, raw):
            self._json_response(401, {"error": "Invalid or missing service authentication"})
            return
        # The routes below read the body themselves; hand them the bytes read here.
        self.rfile = _io.BytesIO(raw)
        if self.path == "/cognitive/run":
            self._cognitive_run()
        elif self.path == "/alignment/run":
            try:
                params = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                params = {}
            code, body = _start_alignment_run(params if isinstance(params, dict) else {})
            self._json_response(code, body)
        elif self.path == "/pipeline/run":
            self._pipeline_run()
        elif self.path == "/maintenance/enter":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                params = json.loads(body)
            except json.JSONDecodeError:
                params = {}
            reason = params.get("reason", "manual")
            entered_by = params.get("entered_by", "api")
            ttl_seconds = params.get("ttl_seconds")
            try:
                ttl_seconds = (None if ttl_seconds is None
                               else max(1, min(int(ttl_seconds), MAINTENANCE_TTL_MAX_SECONDS)))
            except (TypeError, ValueError):
                ttl_seconds = None
            result = enter_maintenance(reason=reason, entered_by=entered_by, ttl_seconds=ttl_seconds)
            log.warning("🔧 MAINTENANCE MODE ENTERED: %s (by %s, ttl=%ss)",
                        reason, entered_by, result.get("ttl_seconds"))
            self._json_response(200, result)
        elif self.path == "/maintenance/exit":
            result = exit_maintenance()
            log.warning("🔧 MAINTENANCE MODE EXITED (duration: %s sec)",
                        result.get("duration_seconds", "unknown"))
            self._json_response(200, result)
        elif self.path == "/surgeon/config":
            self._handle_surgeon_config()
        elif self.path == "/surgeon/approve":
            self._handle_surgeon_approve()
        elif self.path == "/surgeon/reject":
            self._handle_surgeon_reject()
        elif self.path == "/notify/chaos_injection":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                data = {}
            if not isinstance(data, dict):
                data = {}
            problem = chaos_target_problem(data.get("service", ""), data.get("file", ""))
            if problem:
                log.warning("Chaos notification refused: %s", problem)
                self._json_response(400, {"status": "refused", "reason": problem})
                return
            # Spawn background thread to handle repair — return immediately
            thread = threading.Thread(target=_handle_chaos_notification, args=(data,), daemon=True)
            thread.start()
            self._json_response(200, {"status": "acknowledged", "service": data.get("service", ""), "file": data.get("file", "")})
        else:
            # Chaos, meditation, and serenity management moved to gaia-monkey:6420
            self._json_response(404, {"error": "not found — chaos endpoints moved to gaia-monkey:6420"})

    def _cognitive_status(self):
        global _cognitive_last_result
        if not _BATTERY_AVAILABLE:
            self._json_response(501, {"error": "cognitive_test_battery not available"})
            return
        summary = {}
        # No whole-battery run on record is unknown, not untrained.
        alignment = "UNKNOWN"
        # The cache empties on every doctor restart; the last whole-battery
        # result is on disk (the dashboard showed UNTRAINED after a restart).
        if not _cognitive_last_result:
            _cognitive_last_result = _load_last_full_result()
        if _cognitive_last_result:
            summary = _cognitive_last_result.get("summary", {})
            summary["run_id"] = _cognitive_last_result.get("run_id")
            summary["completed_at"] = _cognitive_last_result.get("completed_at")
            summary["mode"] = _cognitive_last_result.get("mode")
            summary["target"] = _cognitive_last_result.get("target")
            alignment = _cognitive_last_result.get("alignment", "UNTRAINED")
        self._json_response(200, {"running": _cognitive_running, "alignment": alignment, "last_run": summary,
                                  **_alignment_badges(_cognitive_last_result)})

    def _cognitive_results(self):
        global _cognitive_last_result
        if not _BATTERY_AVAILABLE:
            self._json_response(501, {"error": "cognitive_test_battery not available"})
            return
        # Try loading from file if we don't have cached results
        if not _cognitive_last_result:
            _cognitive_last_result = _load_last_full_result()
        if _cognitive_last_result:
            self._json_response(200, _cognitive_last_result)
        else:
            self._json_response(200, {"message": "no results available — run a battery first"})

    def _cognitive_tests(self):
        if not _BATTERY_AVAILABLE:
            self._json_response(501, {"error": "cognitive_test_battery not available"})
            return
        self._json_response(200, {"tests": _get_test_metadata()})

    def _pipeline_run(self):
        """Proxy POST /pipeline/run to gaia-study."""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            study_url = "http://gaia-study:8766/pipeline/run"
            req = Request(
                study_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            resp = urlopen(req, timeout=15)
            result = json.loads(resp.read().decode())
            self._json_response(resp.status, result)
        except Exception as e:
            log.error("Pipeline run proxy failed: %s", e)
            self._json_response(502, {"error": f"gaia-study unreachable: {e}"})

    def _cognitive_run(self):
        global _cognitive_running, _cognitive_last_result
        if not _BATTERY_AVAILABLE:
            self._json_response(501, {"error": "cognitive_test_battery not available"})
            return
        if _cognitive_running:
            self._json_response(409, {"error": "battery already running"})
            return
        # Parse request body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            params = json.loads(body)
        except json.JSONDecodeError:
            params = {}
        section = params.get("section")
        ids = params.get("ids")
        timeout = params.get("timeout", 30)
        wake_prime = params.get("wake_prime", False)
        full_pipeline = params.get("full_pipeline", False)
        no_think = params.get("no_think", False)
        # i8cd.2: the tier asked, or the voice of the current gear; never an
        # assumed Prime. Resolved here so a bad target is a 400, not a thread
        # that dies in the log.
        try:
            target, target_source = _resolve_battery_target(params.get("target"))
        except ValueError as e:
            self._json_response(400, {"error": str(e)})
            return

        def _run():
            global _cognitive_running, _cognitive_last_result
            try:
                _cognitive_running = True
                # Optionally wake gaia-prime before running tests
                if wake_prime:
                    log.info("Cognitive battery: sending wake signal to gaia-core (prime)")
                    try:
                        data = json.dumps({}).encode()
                        req = Request(
                            "http://gaia-core:6415/sleep/wake",
                            data=data,
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        urlopen(req, timeout=10)
                        # Wait for core to be active
                        import time as _time
                        for _ in range(30):
                            _time.sleep(2)
                            try:
                                resp = urlopen("http://gaia-core:6415/health", timeout=5)
                                health = json.loads(resp.read().decode())
                                if health.get("sleep_state") == "active":
                                    break
                            except Exception:
                                pass
                    except Exception as e:
                        log.warning("Wake signal failed: %s", e)
                result = _run_cognitive_battery(section=section, ids=ids, timeout=timeout, full_pipeline=full_pipeline, target=target, no_think=no_think)
                # Only the whole battery sets her tag (a section run kept apart).
                if (result or {}).get("scope", "full") == "full":
                    _cognitive_last_result = result
                # Regenerate rubric after battery (tests may have been updated)
                try:
                    _generate_rubric()
                except Exception:
                    log.debug("Rubric regeneration after battery failed", exc_info=True)
            except Exception:
                log.error("[GAIA-DOCTOR-025] Cognitive battery failed", exc_info=True)
            finally:
                _cognitive_running = False

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        self._json_response(202, {"status": "started", "section": section, "ids": ids, "full_pipeline": full_pipeline,
                                  "target": target, "target_source": target_source})

    def _handle_logs(self):
        """Query Elasticsearch for recent logs.

        GET /logs?minutes=60&service=gaia-core&size=50  → recent errors
        GET /logs/counts?minutes=60                     → error counts by service
        """
        from urllib.parse import urlparse, parse_qs
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        minutes = int(params.get("minutes", ["60"])[0])
        service = params.get("service", [None])[0]
        size = int(params.get("size", ["50"])[0])

        if parsed.path == "/logs/counts":
            result = _es_service_error_counts(minutes=minutes)
            self._json_response(200, result)
        else:
            errors = _es_recent_errors(minutes=minutes, service=service, size=size)
            # Enrich log entries with hints from the error registry
            import re as _re
            _gaia_code_re = _re.compile(r'GAIA-[A-Z]+-\d{3}')
            registry = _get_error_registry()
            for entry in errors:
                msg = entry.get("message", "")
                # Check for error_code already in structured JSON fields
                code = entry.get("error_code") or entry.get("gaia", {}).get("error_code", "")
                if not code:
                    # Try to extract from message text
                    m = _gaia_code_re.search(msg)
                    if m:
                        code = m.group(0)
                if code:
                    defn = registry["lookup"](code)
                    if defn:
                        entry["error_code"] = code
                        entry["error_hint"] = defn.hint
                        entry["error_category"] = defn.category.value
            self._json_response(200, {"count": len(errors), "errors": errors})

    def _handle_errors(self):
        """List all registered GAIA error codes with hints."""
        registry = _get_error_registry()
        errors = {}
        for code, defn in registry["all_errors"]().items():
            errors[code] = {
                "message": defn.message,
                "hint": defn.hint,
                "level": logging.getLevelName(defn.level),
                "category": defn.category.value,
            }
        self._json_response(200, {"count": len(errors), "errors": errors})

    def _handle_surgeon_config(self):
        global _surgeon_approval_required
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            params = json.loads(body)
        except json.JSONDecodeError:
            params = {}
        if "approval_required" in params:
            _surgeon_approval_required = bool(params["approval_required"])
            _save_surgeon_config()
            log.info("Surgeon approval mode: %s", "ON" if _surgeon_approval_required else "OFF")
        self._json_response(200, {"approval_required": _surgeon_approval_required})

    def _handle_surgeon_approve(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            params = json.loads(body)
        except json.JSONDecodeError:
            self._json_response(400, {"error": "invalid JSON"})
            return
        repair_id = params.get("repair_id")
        if not repair_id:
            self._json_response(400, {"error": "repair_id required"})
            return
        # Find in queue
        proposal = None
        for i, p in enumerate(_surgeon_queue):
            if p["repair_id"] == repair_id:
                proposal = _surgeon_queue.pop(i)
                break
        if not proposal:
            self._json_response(404, {"error": f"repair {repair_id} not found in queue"})
            return
        # Apply the fix
        service = proposal["service"]
        container_path = proposal["container_path"]
        fixed_code = proposal["fixed_code"]
        file_path = proposal["file"]

        # A lint-autofix proposal queued before rdq1.8: the doctor no longer
        # edits code, so it is declined, not applied.
        if proposal.get("method") == "lint_autofix":
            proposal["status"] = "declined"
            proposal["resolved_at"] = datetime.now(timezone.utc).isoformat()
            _surgeon_history.append(proposal)
            if len(_surgeon_history) > 50:
                _surgeon_history[:] = _surgeon_history[-50:]
            self._json_response(409, {"error": "lint autofix retired: fix the code in candidates/",
                                      "repair_id": repair_id})
            return

        if not _write_container_file(service, container_path, fixed_code):
            proposal["status"] = "apply_failed"
            proposal["resolved_at"] = datetime.now(timezone.utc).isoformat()
            _surgeon_history.append(proposal)
            if len(_surgeon_history) > 50:
                _surgeon_history[:] = _surgeon_history[-50:]
            self._json_response(500, {"error": "failed to write fixed code", "repair_id": repair_id})
            return

        check = _validate_repair(service, container_path)
        if check["valid"]:
            # Restart container
            try:
                subprocess.run(["docker", "restart", service], capture_output=True, text=True, timeout=30)
            except Exception:
                pass
            proposal["status"] = "approved"
            proposal["resolved_at"] = datetime.now(timezone.utc).isoformat()
            _surgeon_history.append(proposal)
            if len(_surgeon_history) > 50:
                _surgeon_history[:] = _surgeon_history[-50:]
            _notify_monkey_repair_success(service, file_path)
            log.info("Surgeon repair APPROVED and applied: %s for %s", repair_id, file_path)
            self._json_response(200, {"status": "approved", "repair_id": repair_id, "validation": "passed"})
        else:
            # Validation failed — revert and report
            proposal["status"] = "apply_failed"
            proposal["validation_error"] = check["reason"]
            proposal["resolved_at"] = datetime.now(timezone.utc).isoformat()
            _surgeon_history.append(proposal)
            if len(_surgeon_history) > 50:
                _surgeon_history[:] = _surgeon_history[-50:]
            log.warning("Surgeon repair approved but validation FAILED for %s: %s", repair_id, check["reason"])
            self._json_response(200, {"status": "validation_failed", "repair_id": repair_id, "reason": check["reason"]})

    def _handle_surgeon_reject(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            params = json.loads(body)
        except json.JSONDecodeError:
            self._json_response(400, {"error": "invalid JSON"})
            return
        repair_id = params.get("repair_id")
        if not repair_id:
            self._json_response(400, {"error": "repair_id required"})
            return
        proposal = None
        for i, p in enumerate(_surgeon_queue):
            if p["repair_id"] == repair_id:
                proposal = _surgeon_queue.pop(i)
                break
        if not proposal:
            self._json_response(404, {"error": f"repair {repair_id} not found in queue"})
            return
        proposal["status"] = "rejected"
        proposal["resolved_at"] = datetime.now(timezone.utc).isoformat()
        _surgeon_history.append(proposal)
        if len(_surgeon_history) > 50:
            _surgeon_history[:] = _surgeon_history[-50:]
        log.info("Surgeon repair REJECTED: %s for %s", repair_id, proposal["file"])
        self._json_response(200, {"status": "rejected", "repair_id": repair_id})

    def _json_response(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass  # suppress per-request logging


def start_http_server():
    server = HTTPServer(("0.0.0.0", HTTP_PORT), DoctorHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    log.info("HTTP server listening on port %d", HTTP_PORT)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    log.info("gaia-doctor starting (poll=%ds, threshold=%d, cooldown=%ds)",
             POLL_INTERVAL, FAILURE_THRESHOLD, RESTART_COOLDOWN)
    _init_state()
    install_outbound_signing()
    start_http_server()

    while True:
        try:
            poll_cycle()
        except Exception:
            log.error("Error in poll cycle", exc_info=True)
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()