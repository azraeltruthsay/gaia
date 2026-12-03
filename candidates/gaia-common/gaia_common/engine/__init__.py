"""Backward-compatibility shim: the engine is the gaia_engine package
(gaia-engine/, its own repo, mounted into every container that runs it).

Delegation only. Until 2026-12-02 this package also held ~4,000 lines of old
copies of engine modules (core, manager, rome, ...) that it fell back to when
gaia_engine didn't import: a second, stale engine that could run silently.
Removed (rdq1.5). Import companion modules from gaia_engine directly
(gaia_engine.cogpacket_compressor, gaia_engine.rome, ...).

Names resolve lazily so managed/standby mode doesn't import torch.
"""

_EXPORTS = {
    "GAIAEngine": "gaia_engine.core",
    "serve": "gaia_engine.core",
    "EngineManager": "gaia_engine.manager",
    "serve_managed": "gaia_engine.manager",
    "compose_thoughts": "gaia_engine.thought_composer",
    "estimate_composed_size": "gaia_engine.thought_composer",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(module), name)
