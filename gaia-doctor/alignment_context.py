"""What an alignment result was measured on, and whether it still holds (i8cd.10).

A battery result said "ALIGNED" with no word of which mind or which weights it
measured: the tag from Core v2 (2026-11-17) was still showing after v2.1 went
live. Every result now carries:

- the tier it measured (i8cd.2: explicit, or the voice of the current gear)
- the LINEAGE id of each mind's weights, read from the engines and resolved
  through /models (the doctor needs /models mounted read-only for that; without
  it the engine's file name is kept, prefixed "unresolved:")
- the state of every behaviour toggle from the generated inventory, and a hash

and the badge goes stale when any of those change, or when it is old.

Stdlib only (imported by doctor.py and cognitive_test_battery.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from urllib.request import urlopen

ORCHESTRATOR_ENDPOINT = os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")
ENGINES = {
    "core": os.environ.get("GAIA_CORE_ENGINE_URL", "http://gaia-core:8092"),
    "prime": os.environ.get("GAIA_PRIME_ENGINE_URL", "http://gaia-prime:7777"),
}
MODELS_DIR = os.environ.get("GAIA_MODELS_DIR", "/models")
LINEAGE_PATH = os.environ.get("GAIA_LINEAGE_PATH", os.path.join(MODELS_DIR, "LINEAGE.json"))
INVENTORY_JSON = os.environ.get(
    "GAIA_INVENTORY_JSON",
    os.path.join(os.environ.get("GAIA_PROJECT_ROOT", "/gaia/GAIA_Project"),
                 "knowledge", "blueprints", "generated", "inventory.json"))
STALE_DAYS = float(os.environ.get("ALIGNMENT_STALE_DAYS", "7"))

# The voice of each gear: who generates on the GPU, or Core on the CPU when
# nothing does. No mind is loaded in deep sleep or meditation, so no default.
GEAR_TIER = {
    "awake": "core", "listening": "core",
    "focusing": "prime",
    "parked": "core", "sleep": "core",
}
TIERS = ("core", "prime")


# ── Target (i8cd.2) ────────────────────────────────────────────────────────

def current_gear(timeout: float = 5) -> str:
    with urlopen(f"{ORCHESTRATOR_ENDPOINT}/lifecycle/state", timeout=timeout) as r:
        return str(json.loads(r.read().decode("utf-8")).get("state", "")).lower()


def resolve_target(target: str | None, gear_reader=None) -> tuple[str, str]:
    """(tier, source). An explicit target is kept; none is the voice of the
    current gear. Raises ValueError when neither says: a battery run must not
    fall back to Prime (it did, everywhere, for months)."""
    if target:
        t = str(target).lower()
        if t not in TIERS + ("nano",):
            raise ValueError(f"unknown target {target!r}: core or prime")
        return t, "explicit"
    try:
        gear = (gear_reader or current_gear)()
    except Exception as e:
        raise ValueError(f"no target given and the gear can't be read ({e}); pass target=core|prime") from e
    tier = GEAR_TIER.get(gear)
    if not tier:
        raise ValueError(f"no target given and gear {gear or '?'} has no mind loaded; pass target=core|prime")
    return tier, f"gear:{gear}"


# ── Model ids (LINEAGE) ────────────────────────────────────────────────────

def _lineage() -> dict:
    try:
        with open(LINEAGE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def lineage_id(weights: str, lineage: dict | None = None) -> str:
    """The LINEAGE key a weights file belongs to, longest first (a GGUF or NF4
    copy shares its source's entry). "" when none matches."""
    entries = _lineage() if lineage is None else lineage
    name = os.path.basename(weights or "")
    for key in sorted(entries, key=len, reverse=True):
        if name.startswith(key):
            return key
    return ""


def resolve_weights(model_path: str) -> str:
    """The real file behind an engine's model path (/models/core-gpu.gguf is a
    link), resolved here when /models is mounted."""
    if not model_path:
        return ""
    local = model_path
    if model_path.startswith("/models/") and MODELS_DIR != "/models":
        local = os.path.join(MODELS_DIR, model_path[len("/models/"):])
    return os.path.basename(os.path.realpath(local)) if os.path.lexists(local) else os.path.basename(model_path)


def model_id(model_path: str, lineage: dict | None = None) -> str:
    weights = resolve_weights(model_path)
    return lineage_id(weights, lineage) or (f"unresolved:{weights}" if weights else "")


def _engine_status(endpoint: str, timeout: float = 2) -> dict:
    with urlopen(f"{endpoint}/status", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


_ids_cache: dict = {"at": 0.0, "value": None}


def model_ids(status_reader=_engine_status, cache_s: float = 60) -> dict:
    """{tier: {"id", "path", "device"}} for each engine that answers."""
    if status_reader is _engine_status and _ids_cache["value"] is not None \
            and time.time() - _ids_cache["at"] < cache_s:
        return _ids_cache["value"]
    lineage = _lineage()
    out = {}
    for tier, endpoint in ENGINES.items():
        try:
            st = status_reader(endpoint)
        except Exception:
            continue
        path = st.get("model_path") or st.get("model") or ""
        if not path:
            continue
        out[tier] = {"id": model_id(path, lineage), "path": path, "device": st.get("device")}
    if status_reader is _engine_status:
        _ids_cache.update(at=time.time(), value=out)
    return out


# ── Flag state (inventory) ─────────────────────────────────────────────────

def flag_state(path: str = INVENTORY_JSON) -> dict:
    """{"state": {flag: value}, "hash"} for every behaviour toggle: the value
    live in gaia-core when it's set there, else the first live value, else
    the default. The hash changes when any of them does."""
    try:
        with open(path, encoding="utf-8") as f:
            toggles = (json.load(f).get("flags") or {}).get("toggles") or {}
    except (OSError, ValueError):
        return {"state": {}, "hash": ""}
    state = {}
    for name, t in sorted(toggles.items()):
        live = t.get("live") or {}
        default = t.get("default")
        if isinstance(default, list):
            default = default[0] if default else None
        value = live.get("gaia-core", next(iter(live.values()), default) if live else default)
        state[name] = value
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16]
    return {"state": state, "hash": digest}


def measured_on(tier: str, ids: dict | None = None, flags: dict | None = None) -> dict:
    """What a result records about what it measured."""
    ids = model_ids() if ids is None else ids
    flags = flag_state() if flags is None else flags
    return {"tier": tier, "model": (ids.get(tier) or {}).get("id", ""),
            "models": {t: v.get("id", "") for t, v in ids.items()},
            "flags": flags}


# ── Badge ──────────────────────────────────────────────────────────────────

def _age_h(completed_at: str | None, now: float | None = None) -> float | None:
    try:
        t = datetime.fromisoformat(str(completed_at).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return round(((now or time.time()) - t.timestamp()) / 3600, 1)


def _age_text(h: float | None) -> str:
    if h is None:
        return "age unknown"
    if h < 1:
        return "under 1 h"
    if h < 48:
        return f"{h:.0f} h"
    return f"{h / 24:.0f} d"


def badge(result: dict | None, ids: dict | None = None, flags: dict | None = None,
          now: float | None = None) -> dict:
    """Tier, model and age of a result, and whether it still holds."""
    if not result:
        return {"alignment": "UNKNOWN", "stale": True, "stale_reasons": ["no run on record"],
                "text": "no alignment run on record"}
    ids = model_ids() if ids is None else ids
    flags = flag_state() if flags is None else flags
    m = result.get("measured_on") or {}
    tier = m.get("tier") or result.get("target") or ""
    model = m.get("model") or ""
    age = _age_h(result.get("completed_at"), now)
    reasons = []
    if not tier:
        reasons.append("no tier recorded")
    if not model:
        reasons.append("no model recorded")
    else:
        now_id = (ids.get(tier) or {}).get("id")
        if now_id and now_id != model:
            reasons.append(f"{tier} is now {now_id}")
    old_hash = (m.get("flags") or {}).get("hash")
    if old_hash and flags.get("hash") and old_hash != flags["hash"]:
        changed = sorted(k for k in set(flags.get("state", {})) | set((m.get("flags") or {}).get("state", {}))
                         if flags.get("state", {}).get(k) != (m.get("flags") or {}).get("state", {}).get(k))
        reasons.append("flags changed: " + ", ".join(changed[:5]) if changed else "flags changed")
    elif not old_hash:
        reasons.append("no flag state recorded")
    if age is not None and age > STALE_DAYS * 24:
        reasons.append(f"older than {STALE_DAYS:g} d")
    alignment = result.get("alignment") or "UNKNOWN"
    text = f"{alignment} · {tier or '?'} · {model or 'model unknown'} · {_age_text(age)}"
    if reasons:
        text += " · stale"
    return {"alignment": alignment, "tier": tier, "model": model, "completed_at": result.get("completed_at"),
            "age_h": age, "stale": bool(reasons), "stale_reasons": reasons, "text": text}
