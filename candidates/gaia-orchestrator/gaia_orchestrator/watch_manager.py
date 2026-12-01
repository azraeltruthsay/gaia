"""
GPU watch state — which tier holds the GPU, as last detected (/watch/state).

The rotation this module once ran (Core and Nano migrated to CPU while
Prime loaded as a guest in Core's engine) was superseded by the lifecycle
machine and consciousness matrix: /watch/focus and /watch/idle hand off to
the lifecycle machine. What's left is the state the doctor's OOM handling
reads, refreshed from the engines (rdq1, 2026-12-01: gaia-nano retired).
"""

import asyncio
import logging
import os

import httpx

from .config import get_config
from .state import StateManager
from .models.schemas import GPUWatchState, TierDevice

logger = logging.getLogger("GAIA.Orchestrator.Watch")


class WatchManager:
    """Manages GPU watch rotation between cognitive tiers."""

    def __init__(self, state_manager: StateManager, gpu_manager):
        self.state_manager = state_manager
        self.gpu_manager = gpu_manager
        self.config = get_config()

        # Tier inference endpoints (inside Docker network)
        self._endpoints = {
            "core": os.environ.get("CORE_INFERENCE_ENDPOINT", "http://gaia-core:8092"),
        }

        # Auto-detect current GPU state on startup
        import asyncio
        asyncio.get_event_loop().call_soon(lambda: asyncio.ensure_future(self._auto_detect_state()))

    @property
    def watch_state(self) -> GPUWatchState:
        return self.state_manager.state.watch

    async def get_state(self) -> dict:
        """Get current watch rotation state including live VRAM from tiers."""
        ws = self.watch_state
        tiers = {}
        for name, tier in ws.tiers.items():
            t = tier.model_dump()
            # Enrich with live data if endpoint is reachable
            endpoint = self._endpoints.get(name)
            if endpoint:
                try:
                    async with httpx.AsyncClient(timeout=3) as client:
                        resp = await client.get(f"{endpoint}/status")
                        if resp.status_code == 200:
                            live = resp.json()
                            t["vram_mb"] = live.get("vram_mb", 0)
                            t["kv_cache_warm"] = live.get("kv_cache", {}).get("hits", 0) > 0
                            t["model_path"] = live.get("model", "")
                except Exception:
                    pass
            tiers[name] = t

        return {
            "gpu_state": ws.gpu_state.value,
            "tiers": tiers,
            "last_transition": ws.last_transition.isoformat() if ws.last_transition else None,
            "transition_reason": ws.transition_reason,
            "transitions_total": ws.transitions_total,
        }

    async def _auto_detect_state(self):
        """Detect current GPU state by probing tier endpoints on startup."""
        await asyncio.sleep(10)  # Wait for services to be reachable

        for tier_name, endpoint in self._endpoints.items():
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    # Try /status (GAIA Engine) then /device/status (legacy inference_server)
                    resp = await client.get(f"{endpoint}/status")
                    if resp.status_code == 404:
                        resp = await client.get(f"{endpoint}/device/status")
                    if resp.status_code == 200:
                        data = resp.json()
                        vram = data.get("vram_mb", 0)
                        model = data.get("model", "")
                        if vram > 100:
                            device = TierDevice.GPU_SAFETENSORS
                        elif model:
                            device = TierDevice.CPU_GGUF
                        else:
                            device = TierDevice.UNLOADED

                        async with self.state_manager.modify() as state:
                            state.watch.tiers[tier_name].device = device
                            state.watch.tiers[tier_name].vram_mb = vram
                            state.watch.tiers[tier_name].model_path = model
                            state.watch.tiers[tier_name].inference_endpoint = endpoint

                        logger.info("WATCH auto-detect: %s = %s (%dMB)", tier_name, device.value, vram)
            except Exception as e:
                logger.debug("WATCH auto-detect %s failed: %s", tier_name, e)

        # Check Prime standby
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get("http://gaia-prime:7777/health")
                if resp.status_code == 200:
                    data = resp.json()
                    mode = data.get("mode", "unknown")
                    loaded = data.get("model_loaded", False)
                    device = TierDevice.GPU_SAFETENSORS if loaded else TierDevice.UNLOADED

                    async with self.state_manager.modify() as state:
                        state.watch.tiers["prime"].device = device
                        state.watch.tiers["prime"].inference_endpoint = "http://gaia-prime:7777"

                    logger.info("WATCH auto-detect: prime = %s (mode=%s)", device.value, mode)
        except Exception:
            pass

        logger.info("WATCH auto-detect complete")
