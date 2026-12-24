"""One default and one reader for flags read in more than one place (s762).

The flag ledger (knowledge/blueprints/generated/FLAGS.md) found flags read with
different defaults in different modules. Each default here is the one
production actually runs, from compose or the constants file, so a module that
reads the flag without compose's value behaves as production does.

Stdlib only: gaia-common is imported by every service, the doctor included.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

_TRUE = {"1", "true", "yes", "y", "on"}

# GAIA_BACKEND: production compose sets auto (the mind on the GPU generates).
BACKEND_DEFAULT = "auto"
# Old backend names still found in env files and the candidate compose.
BACKEND_COMPAT = {"gpu_prime": "prime", "cpu_prime": "prime", "thinker": "prime"}

# OBSERVER_USE_LLM: compose leaves it unset; gaia_constants.json says true,
# and that is what the Observer has run with.
OBSERVER_USE_LLM_DEFAULT = True

# GAIA_AUTOLOAD_MODELS: gaia-core's model pool loads at start. Code default off;
# both composes set 1. Not the same switch as the entrypoint's GAIA_AUTOLOAD_MODEL
# (no S), which makes the embedded engine load Core's weights at container start
# (0 live: the orchestrator loads them on a gear shift).
AUTOLOAD_MODELS_DEFAULT = False


def truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUE
    return bool(value)


def normalize_backend(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    v = value.strip()
    return BACKEND_COMPAT.get(v, v)


def gaia_backend(fallback: Optional[str] = BACKEND_DEFAULT) -> Optional[str]:
    """GAIA_BACKEND with legacy names mapped to the current ones; unset or empty
    gives `fallback` (production's auto unless the caller has a config value)."""
    # Each read below names its default as a literal: the flag ledger reads it.
    raw = os.getenv("GAIA_BACKEND", "auto")
    if "GAIA_BACKEND" not in os.environ or not raw.strip():
        return normalize_backend(fallback)
    return normalize_backend(raw)


def observer_use_llm(constants: Optional[Mapping[str, Any]] = None) -> bool:
    """OBSERVER_USE_LLM: the environment first, then the constants file, then
    the default production runs with."""
    if "OBSERVER_USE_LLM" in os.environ:
        return truthy(os.getenv("OBSERVER_USE_LLM", "1"))
    if constants is not None and "OBSERVER_USE_LLM" in constants:
        return truthy(constants["OBSERVER_USE_LLM"])
    return OBSERVER_USE_LLM_DEFAULT


def autoload_models() -> bool:
    """GAIA_AUTOLOAD_MODELS=1: gaia-core loads its model pool at start.

    GAIA_AUTOLOAD_MODEL (no S) is the entrypoint's own switch and isn't read
    here: folding it in would flip production, which sets it 0 and this 1.
    Set alone, it most likely meant this one, so say so rather than guess."""
    if "GAIA_AUTOLOAD_MODELS" not in os.environ:
        if "GAIA_AUTOLOAD_MODEL" in os.environ:
            logger.warning(
                "GAIA_AUTOLOAD_MODEL is set but GAIA_AUTOLOAD_MODELS isn't: the model "
                "pool reads GAIA_AUTOLOAD_MODELS (default off). GAIA_AUTOLOAD_MODEL "
                "only makes entrypoint.sh load the engine's weights at start.")
        return AUTOLOAD_MODELS_DEFAULT
    return os.getenv("GAIA_AUTOLOAD_MODELS", "0").strip() == "1"


# SERVICE_AUTH_MODE: how a service treats a call without a valid service
# signature (service_auth.py, the doctor and the monkey read the same flag).
# log: the call goes through and a "harden-log:" warning names the caller and
# route; enforce: the call is refused with 401. Unknown values read as log.
SERVICE_AUTH_MODE_DEFAULT = "log"


def service_auth_mode() -> str:
    raw = os.getenv("SERVICE_AUTH_MODE", "log").strip().lower()
    return "enforce" if raw == "enforce" else SERVICE_AUTH_MODE_DEFAULT


def service_auth_dev() -> bool:
    """GAIA_SERVICE_AUTH_DEV=1: a service with no service key lets calls through
    in enforce mode too (throwaway and development runs only)."""
    return truthy(os.getenv("GAIA_SERVICE_AUTH_DEV", "0"))

def mcp_speaker_mode() -> str:
    """MCP_SPEAKER_MODE=log|enforce (default log): who asked for a call.
    enforce: gaia-mcp refuses a T2 call that carries no speaker (or one that
    isn't a mapping), refuses to park a T3 request from someone other than
    Azrael, and approves a code only when Azrael's turn sent it; gaia-core
    doesn't forward a code typed by anyone else. log: those go on as before and
    each is logged at WARNING with the prefix "harden-log:"."""
    v = os.getenv("MCP_SPEAKER_MODE", "log").strip().lower()
    return "enforce" if v == "enforce" else "log"

def _mode(name: str, raw: str) -> str:
    """log|enforce. Anything else is log: a typo never cuts a caller off."""
    value = (raw or "").strip().lower()
    if value not in ("log", "enforce"):
        if value:
            logger.warning("%s=%r is not log or enforce; using log", name, raw)
        return "log"
    return value


def operator_identity_mode() -> str:
    """OPERATOR_IDENTITY_MODE: enforce = operator only from a signed transport
    (and never for a packet with no source); log = the label still decides,
    and a turn that enforce would not treat as the operator is logged."""
    return _mode("OPERATOR_IDENTITY_MODE", os.getenv("OPERATOR_IDENTITY_MODE", "log"))


def quoted_tool_call_mode() -> str:
    """QUOTED_TOOL_CALL_MODE: enforce = a tool call inside a fenced code block
    of a reply is shown as text, not run; log = it runs, and is logged."""
    return _mode("QUOTED_TOOL_CALL_MODE", os.getenv("QUOTED_TOOL_CALL_MODE", "log"))

# READ_FILE_SCOPE_MODE: gaia-mcp's read_file keeps out of version-control
# internals, logs, conversation transcripts and session stores. "log" (the
# default) still reads them and logs each read it would refuse with the
# prefix "harden-log:"; "enforce" refuses them.
READ_FILE_SCOPE_MODE_DEFAULT = "log"


def read_file_scope_mode() -> str:
    """READ_FILE_SCOPE_MODE: "log" or "enforce"; anything else reads as log."""
    raw = os.getenv("READ_FILE_SCOPE_MODE", "log").strip().lower()
    return "enforce" if raw == "enforce" else READ_FILE_SCOPE_MODE_DEFAULT

# Edge hardening switches. "log" lets a request through and logs, at WARNING
# with the prefix "harden-log:", what enforce would refuse; "enforce" refuses.
_MODES = ("log", "enforce")


def _mode(name: str, raw: str) -> str:
    value = (raw or "").strip().lower()
    if value in _MODES:
        return value
    if value:
        logger.warning("%s=%r is not one of %s; using log", name, raw, "/".join(_MODES))
    return "log"


def web_auth_mode() -> str:
    """WEB_AUTH_MODE: gaia-web's operator login and dashboard-header check."""
    return _mode("WEB_AUTH_MODE", os.getenv("WEB_AUTH_MODE", "log"))


def trusted_host_mode() -> str:
    """TRUSTED_HOST_MODE: the Host header allowlist on every HTTP service."""
    return _mode("TRUSTED_HOST_MODE", os.getenv("TRUSTED_HOST_MODE", "log"))


def terminal_enabled() -> bool:
    """TERMINAL_ENABLED: gaia-web's container terminal websocket. Off unless set."""
    return truthy(os.getenv("TERMINAL_ENABLED", "0"))
