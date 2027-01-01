"""
Consciousness Matrix — the gearbox for GAIA's Sovereign Duality.

Each tier (Core, Prime) exists in one of three consciousness levels:
  3 = Conscious  (GPU, safetensors, full activation capture)
  2 = Subconscious (CPU, GGUF, moderate speed, always-available)
  1 = Unconscious   (unloaded, no resources)

Gear mapping (measured on RTX 5080 16GB):
  Gear P  = PARKED     Core=CPU, Prime=off           ~0 GPU
  Gear 1  = AWAKE      Core=GPU (~8.8GB), Prime=CPU  ~8.8 GB
  Gear 2  = FOCUSING   Prime=GPU (~4.6GB), Core=CPU  ~4.6 GB
  Gear 0  = DEEP_SLEEP Everything off                 ~0 GPU

The "clutch" is the transition protocol: capture context via Neural
Handoff before unloading GPU tier, replay into CPU backend after load.
gaia-nano, the retired third tier, is gone from the matrix (rdq1, 2026-12-01).
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Dict, Optional

import httpx

logger = logging.getLogger("GAIA.Orchestrator.Consciousness")


class ConsciousnessLevel(IntEnum):
    UNCONSCIOUS = 1   # Unloaded, no resources
    SUBCONSCIOUS = 2  # CPU (GGUF via llama-server)
    CONSCIOUS = 3     # GPU (safetensors via GAIA Engine)


@dataclass
class TierState:
    """Live state of a single cognitive tier."""
    tier: str
    target: ConsciousnessLevel = ConsciousnessLevel.UNCONSCIOUS
    actual: ConsciousnessLevel = ConsciousnessLevel.UNCONSCIOUS
    gpu_mb: int = 0
    ram_mb: int = 0
    healthy: bool = False
    last_probe: float = 0.0
    transitioning: bool = False
    loading: bool = False  # uxfh: the engine reports a load in progress
    error: str = ""
    # gqqd: the last Neural Handoff across a gear shift: {"at", "result",
    # "tokens", "cached_prefix_tokens", "live_kv_tokens", "text_age_s", ...};
    # result is replayed / own_prefix / nothing_held / skipped_stale /
    # skipped_outgoing (yj81.1: a tier leaving the GPU) / capture_failed /
    # replay_failed. "tokens" is the carried text's own
    # length as the replay read it (yj81). The doctor alarms on a failure (it
    # failed silently for three weeks); skipped_stale is not one.
    last_handoff: Optional[dict] = None

    @property
    def ok(self) -> bool:
        return (self.target == self.actual and self.healthy
                and not self.transitioning and not self.loading)

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "target": self.target.name.lower(),
            "actual": self.actual.name.lower(),
            "target_level": int(self.target),
            "actual_level": int(self.actual),
            "gpu_mb": self.gpu_mb,
            "ram_mb": self.ram_mb,
            "healthy": self.healthy,
            "ok": self.ok,
            "transitioning": self.transitioning,
            "loading": self.loading,
            "error": self.error,
            "last_handoff": self.last_handoff,
        }


class ConsciousnessMatrix:
    """
    Tracks and manages consciousness states for all cognitive tiers.

    The matrix is the single source of truth for what state each tier
    SHOULD be in (target) and what state it IS in (actual). The
    Orchestrator calls transition methods to change targets, and the
    matrix validates by polling actual resource usage.
    """

    def __init__(self, lifecycle_machine=None):
        self._lifecycle_machine = lifecycle_machine
        # a0un: the explicit shift (awake/focusing/... via the API) being applied
        # now, so a wake signal can stand aside instead of overriding it.
        self._explicit_config_in_flight: Optional[str] = None

        # Load defaults from shared constants, with env var overrides
        cfg = self._load_config()

        # Tier engine endpoints
        self._endpoints = {
            "core": os.environ.get("CORE_INFERENCE_ENDPOINT", cfg["inference_endpoints"].get("core", "http://gaia-core:8092")),
            "prime": os.environ.get("PRIME_INFERENCE_ENDPOINT", cfg["inference_endpoints"].get("prime", "http://gaia-prime:7777")),
        }

        # Safetensors model paths (for state 3 = Conscious/GPU)
        self._gpu_models = {
            # CORE_GPU_MODEL_PATH (frlp): what gear 1 loads onto the GPU. A
            # .gguf runs on gaia_cpp (llama.cpp CUDA; Q6_K + mmproj + MTP);
            # unset keeps the torch path (CORE_SAFETENSORS_PATH, NF4).
            "core": (os.environ.get("CORE_GPU_MODEL_PATH")
                     or os.environ.get("CORE_SAFETENSORS_PATH", cfg["gpu_models"].get("core", "/models/core"))),
            "prime": os.environ.get("PRIME_MODEL_PATH", cfg["gpu_models"].get("prime", "/models/prime")),
        }

        # GGUF model paths (for state 2 = Subconscious/CPU)
        self._cpu_models = {
            "core": os.environ.get("CORE_GGUF_PATH", cfg["cpu_models"].get("core", "/models/core.gguf")),
            "prime": os.environ.get("PRIME_GGUF_PATH", cfg["cpu_models"].get("prime", "/models/prime.gguf")),
        }

        # The matrix — one entry per tier
        self._tiers: Dict[str, TierState] = {
            "core": TierState(tier="core"),
            "prime": TierState(tier="prime"),
        }

        # Default startup preset — configurable via CONSCIOUSNESS_DEFAULT_PRESET env
        # Options: "awake", "sleep", "unconscious"
        # "awake" = Core GPU, Prime CPU (normal operation)
        # "unconscious" = everything starts unloaded (manual control)
        self._default_preset = os.environ.get("CONSCIOUSNESS_DEFAULT_PRESET", "parked")

        # 8xr4.14: the lifecycle gear is reloaded from disk on boot but tiers
        # follow the startup preset, so a persisted gear can describe a GPU
        # placement that no longer exists. Checked once, after first settle.
        self._boot_label_verified = False

        # Skill adapters to auto-load when a tier enters Subconscious (CPU) mode.
        # GGUF LoRA adapters loaded via /adapter/load with configurable scale.
        self._cpu_adapters = {
            "prime": os.environ.get("PRIME_CPU_ADAPTER", ""),
            "core": os.environ.get("CORE_CPU_ADAPTER", ""),
        }
        self._adapter_scale = float(os.environ.get("CPU_ADAPTER_SCALE", "0.5"))

        self._lock = asyncio.Lock()
        # jykh: one transition per tier at a time (see _transition_tier).
        self._tier_locks: Dict[str, asyncio.Lock] = {}
        self._poll_task: Optional[asyncio.Task] = None
        # yj81.1: CPU loads that finish after the shift has returned (voice first).
        self._background_loads: Dict[str, asyncio.Task] = {}
        self._warm_last = 0.0   # yj81.1 (b): when core's GPU file was last warmed
        self._warm_task: Optional[asyncio.Task] = None

    # ── Public API ────────────────────────────────────────────────────

    def get_matrix(self) -> Dict[str, dict]:
        """Return the full consciousness matrix."""
        return {tier: state.to_dict() for tier, state in self._tiers.items()}

    def get_tier(self, tier: str) -> Optional[TierState]:
        return self._tiers.get(tier)

    async def set_target(self, tier: str, level: ConsciousnessLevel,
                         gpu_freed: Optional[asyncio.Event] = None) -> dict:
        """Set the target consciousness level for a tier.

        This doesn't immediately change the state — it sets the target
        and then executes the transition to reach it.
        """
        if tier not in self._tiers:
            return {"ok": False, "error": f"Unknown tier: {tier}"}

        state = self._tiers[tier]
        old_target = state.target
        state.target = level

        # Only skip if target matches AND actual matches (truly at target)
        if old_target == level and state.actual == level:
            if gpu_freed is not None:
                gpu_freed.set()
            return {"ok": True, "message": "already at target", "tier": tier, "level": level.name}

        logger.info("Consciousness target: %s %s → %s (actual=%s)",
                     tier, old_target.name, level.name, state.actual.name)

        # Execute the transition using ACTUAL state, not old target.
        # The old target may not reflect reality (e.g., load failed, worker crashed).
        result = await self._transition_tier(tier, state.actual, level, gpu_freed=gpu_freed)
        return result

    async def probe_all(self) -> Dict[str, dict]:
        """Probe all tiers and update actual states."""
        for tier in self._tiers:
            await self._probe_tier(tier)
        return self.get_matrix()

    async def start_continuous_poll(self, interval: float = 10.0):
        """Start a background task that continuously validates the matrix.

        On first start, applies the default preset (CONSCIOUSNESS_DEFAULT_PRESET env)
        to set tier targets. Auto-reconcile in the poll loop will then load any
        tiers that aren't at their target level.
        """
        if self._poll_task and not self._poll_task.done():
            return

        # Apply startup preset — sets targets so auto-reconcile can load tiers
        preset = self._default_preset
        if preset != "unconscious" and preset in self._PRESETS:
            targets = self._PRESETS[preset]
            for tier, level in targets.items():
                self._tiers[tier].target = level
            logger.info("Consciousness startup preset: %s (targets: %s)",
                        preset, {t: l.name for t, l in targets.items()})

        self._poll_task = asyncio.create_task(self._poll_loop(interval))
        logger.info("Consciousness matrix continuous poll started (%.0fs interval)", interval)

    def stop_poll(self):
        if self._poll_task:
            self._poll_task.cancel()

    # ── Lifecycle FSM Sync ──────────────────────────────────────────

    # Map consciousness configuration names to lifecycle states
    _CONFIG_TO_LIFECYCLE = {
        "awake": "awake",
        "listening": "listening",  # voice gear (heo): Core-GGUF-GPU + audio
        "focusing": "focusing",
        "sleep": "sleep",
        "deep_sleep": "deep_sleep",
        "parked": "parked",
        "training": "meditation",
    }

    async def _sync_lifecycle(self, config_name: str) -> Optional[dict]:
        """Sync the lifecycle FSM state after a consciousness transition.

        The consciousness matrix handles the actual tier load/unload work.
        This method updates the lifecycle state machine so /lifecycle/state
        reflects the new configuration.
        """
        if not self._lifecycle_machine:
            return None

        try:
            from gaia_common.lifecycle.states import LifecycleState

            target_name = self._CONFIG_TO_LIFECYCLE.get(config_name)
            if not target_name:
                return None

            target = LifecycleState(target_name)
            current = LifecycleState(self._lifecycle_machine._snapshot.state)

            # Already at target — no transition needed
            if current == target:
                return {"lifecycle_sync": "already_at_target", "state": target.value}

            # Use set_state_external since the consciousness matrix has already
            # performed the actual tier load/unload work. We just need the FSM
            # to reflect the new state without re-executing tier actions.
            result = await self._lifecycle_machine.set_state_external(
                target=target,
                reason=f"consciousness_matrix:{config_name}",
            )
            if result.ok:
                logger.info("Lifecycle synced: %s → %s", current.value, target.value)
                return {"lifecycle_sync": "ok", "state": target.value}
            else:
                logger.warning("Lifecycle sync failed: %s", result.error)
                return {"lifecycle_sync": "error", "error": result.error}
        except Exception as e:
            logger.warning("Lifecycle sync failed for %s: %s", config_name, e)
            return {"lifecycle_sync": "error", "error": str(e)[:100]}

    # ── Config Loading ──────────────────────────────────────────────

    @staticmethod
    def _load_config() -> dict:
        """Load tier paths and endpoints from gaia_constants.json."""
        defaults = {
            "inference_endpoints": {"core": "http://gaia-core:8092", "prime": "http://gaia-prime:7777"},
            "gpu_models": {"core": "/models/core", "prime": "/models/prime"},
            "cpu_models": {"core": "/models/core.gguf", "prime": "/models/prime.gguf"},
        }
        try:
            from gaia_common.config import Config
            cfg = Config.get_instance()
            defaults["inference_endpoints"] = dict(cfg.inference_endpoints)
            for tier in ("core", "prime"):
                merged = cfg.model_path(tier, "merged")
                if merged:
                    defaults["gpu_models"][tier] = merged
                gguf = cfg.model_path(tier, "gguf")
                if gguf:
                    defaults["cpu_models"][tier] = gguf
        except Exception:
            pass
        return defaults

    # ── Preset Configurations ─────────────────────────────────────────

    # Tier targets for each configuration.
    # Used by both the public preset methods and _apply_configuration().
    # Sovereign Duality: Two-tier architecture (Core + Prime)
    # Core (gaia_cpp Q6_K, ~12.8 GB on GPU): operator, triage, tools, vision, audio
    # Prime (NF4, ~4.6 GB): deep reasoning, FOCUSING only
    _PRESETS = {
        "awake": {"core": ConsciousnessLevel.CONSCIOUS, "prime": ConsciousnessLevel.SUBCONSCIOUS},
        # Voice gear (heo): same tier layout as awake — Core CONSCIOUS (on GPU) —
        # but _load_tier_gpu loads Core as the GGUF (GPU-offloaded, ~3.7GB) instead
        # of NF4 (~10.5GB) so STT + TTS fit on the GPU alongside it. Prime stays CPU.
        "listening": {"core": ConsciousnessLevel.CONSCIOUS, "prime": ConsciousnessLevel.SUBCONSCIOUS},
        "focusing": {"core": ConsciousnessLevel.SUBCONSCIOUS, "prime": ConsciousnessLevel.CONSCIOUS},
        "sleep": {"core": ConsciousnessLevel.SUBCONSCIOUS, "prime": ConsciousnessLevel.UNCONSCIOUS},
        "deep_sleep": {"core": ConsciousnessLevel.UNCONSCIOUS, "prime": ConsciousnessLevel.UNCONSCIOUS},
        "parked": {"core": ConsciousnessLevel.SUBCONSCIOUS, "prime": ConsciousnessLevel.UNCONSCIOUS},
        "meditation": {"core": ConsciousnessLevel.SUBCONSCIOUS, "prime": ConsciousnessLevel.UNCONSCIOUS},
    }

    async def _apply_configuration(self, config_name: str, sync_lifecycle: bool = True) -> dict:
        """Apply a consciousness configuration to all tiers.

        Args:
            config_name: One of the preset names (awake, focusing, sleep, etc.)
            sync_lifecycle: If True (default), sync the lifecycle FSM after
                applying. Set to False when the LifecycleMachine is the caller
                (it manages its own FSM state to avoid deadlock).

        Returns:
            Dict with configuration name, per-tier results, and optional lifecycle sync.
        """
        targets = self._PRESETS.get(config_name)
        if not targets:
            return {"ok": False, "error": f"Unknown configuration: {config_name}"}

        # Voice gear (heo): _load_tier_gpu picks the Core variant from _active_config
        # (GGUF for "listening", NF4 otherwise). But Core's consciousness LEVEL is
        # CONSCIOUS in BOTH awake & listening, so set_target() short-circuits on the
        # unchanged level and skips the NF4<->GGUF swap. When crossing the listening
        # boundary, reset Core's actual level so the transition re-runs; _load_tier_gpu's
        # exact path-match then swaps the variant (or no-ops if already correct).
        _prev_config = getattr(self, "_active_config", None)
        self._active_config = config_name
        if "listening" in (_prev_config, config_name) and "core" in self._tiers:
            self._tiers["core"].actual = ConsciousnessLevel.UNCONSCIOUS

        results = {}
        if sync_lifecycle:
            self._explicit_config_in_flight = config_name
        try:
            results.update(await self._apply_targets(targets))
        finally:
            if sync_lifecycle and self._explicit_config_in_flight == config_name:
                self._explicit_config_in_flight = None

        result = {"configuration": config_name, "results": results}

        if sync_lifecycle:
            if self._active_config != config_name:
                # a0un: another configuration was applied while this one ran
                # (2026-11-08: a gpu_wake applied focusing mid-awake, then this
                # sync labelled gear 2 "awake"). Don't stamp a state the tiers
                # aren't in.
                logger.warning("Configuration '%s' was replaced by '%s' mid-flight — not syncing lifecycle",
                               config_name, self._active_config)
                result["superseded_by"] = self._active_config
            else:
                lifecycle = await self._sync_lifecycle(config_name)
                if lifecycle:
                    result["lifecycle"] = lifecycle

        # Notify gaia-core to refresh its model pool after tier changes.
        # This clears stale gpu_prime entries that cause ReadTimeout errors.
        await self._notify_core_refresh_pool()

        return result

    async def _apply_targets(self, todo: Dict[str, ConsciousnessLevel]) -> Dict[str, dict]:
        """Move the tiers to their targets, the GPU handed over as soon as it's free.

        Azrael, 2026-11-17: the gear 1 -> 2 shift took ~52 s before Prime could
        answer, because it ran in order: Core off the GPU (1 s), Core's CPU
        load (33 s), then Prime onto the GPU (15 s). Prime only needs the VRAM
        Core frees in the first second. So a tier leaving the GPU unloads
        first; once its VRAM is free, the tier taking the GPU loads while the
        one leaving finishes loading on the CPU, in parallel (they're
        separate engines). Prime answers in ~17 s; Core, the observer in
        gear 2, finishes behind it. Shifts with no GPU handover run in order.
        """
        leaving = [t for t, lv in todo.items()
                   if lv != ConsciousnessLevel.CONSCIOUS
                   and self._tiers[t].actual == ConsciousnessLevel.CONSCIOUS]
        taking = [t for t, lv in todo.items()
                  if lv == ConsciousnessLevel.CONSCIOUS
                  and self._tiers[t].actual != ConsciousnessLevel.CONSCIOUS]
        voice_first = self._VOICE_FIRST and any(lv == ConsciousnessLevel.CONSCIOUS for lv in todo.values())
        if not leaving or not taking:
            # yj81.1 voice first: a message that woke her waited for the whole
            # wake, Prime's CPU copy (the observer) included: 5-30 s of the
            # 15-98 s. A tier only coming up onto the CPU never touches the
            # GPU, so it finishes after the shift returns.
            later = [t for t, lv in todo.items()
                     if voice_first and lv == ConsciousnessLevel.SUBCONSCIOUS
                     and self._tiers[t].actual == ConsciousnessLevel.UNCONSCIOUS]
            results = {t: await self.set_target(t, lv) for t, lv in todo.items() if t not in later}
            for t in later:
                results[t] = self._in_background(t, self.set_target(t, todo[t]))
            return results

        results: Dict[str, dict] = {}
        freed = {t: asyncio.Event() for t in leaving}
        tasks = {t: asyncio.create_task(self.set_target(t, todo[t], gpu_freed=freed[t]))
                 for t in leaving}
        for t in leaving:
            await freed[t].wait()
        stalled = [t for t in leaving if self._tiers[t].actual == ConsciousnessLevel.CONSCIOUS]
        for t in todo:
            if t in leaving:
                continue
            if t in taking and stalled:
                # The GPU wasn't given up (a busy drain, a failed unload): loading
                # another mind onto it now would break the single-holder rule.
                results[t] = {"ok": False, "tier": t,
                              "error": f"GPU still held by {', '.join(stalled)}; not loading {t}"}
                continue
            logger.info("Consciousness: %s takes the GPU while %s loads on CPU", t, ", ".join(leaving))
            results[t] = await self.set_target(t, todo[t])
        for t in leaving:
            if voice_first and not tasks[t].done() and todo[t] == ConsciousnessLevel.SUBCONSCIOUS:
                # yj81.1: the mind leaving the GPU finishes its CPU load behind
                # the one now speaking (it is the observer in the new gear).
                results[t] = self._in_background(t, tasks[t])
            else:
                results[t] = await tasks[t]
        return results

    _VOICE_FIRST = os.environ.get("VOICE_FIRST_SHIFT", "1") == "1"

    def _in_background(self, tier: str, work) -> dict:
        """Let a tier's CPU load finish after the shift returns (yj81.1). Its
        lock is held until then, so a reconcile or the next shift waits for it."""
        task = work if isinstance(work, asyncio.Task) else asyncio.ensure_future(work)
        self._background_loads[tier] = task

        def _done(t: asyncio.Task, tier=tier):
            if self._background_loads.get(tier) is t:
                self._background_loads.pop(tier, None)
            try:
                res = t.result()
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.warning("Consciousness: %s finished loading in the background with an error: %s", tier, e)
                return
            if isinstance(res, dict) and not res.get("ok", True):
                logger.warning("Consciousness: %s background load failed: %s", tier, res.get("error"))
            else:
                logger.info("Consciousness: %s finished loading on CPU after the shift", tier)
            # the model pool learns of the new copy (it was refreshed before it existed)
            asyncio.ensure_future(self._notify_core_refresh_pool())

        task.add_done_callback(_done)
        logger.info("Consciousness: %s keeps loading on CPU; the shift returns now (voice first)", tier)
        return {"ok": True, "tier": tier, "action": "loading_in_background"}

    async def background_settled(self, timeout: float = 600.0) -> None:
        """Wait for CPU loads still running after a shift (tests, tools)."""
        pending = [t for t in self._background_loads.values() if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=timeout)

    @property
    def explicit_config_in_flight(self) -> Optional[str]:
        """The explicit shift being applied right now, if any (a0un)."""
        return self._explicit_config_in_flight

    async def apply_for_lifecycle(self, config_name: str) -> dict:
        """Apply a configuration on behalf of the LifecycleMachine.

        Skips lifecycle sync (the FSM is already managing its own state).
        This is the method LifecycleMachine._execute_transition() calls
        to delegate actual tier load/unload work.
        """
        logger.info("Consciousness applying config for lifecycle: %s", config_name)
        return await self._apply_configuration(config_name, sync_lifecycle=False)

    async def awake(self) -> dict:
        """Gear 1 — AWAKE: Core=GPU (~8.8GB), Prime=CPU"""
        return await self._apply_configuration("awake")

    async def focusing(self) -> dict:
        """Gear 2 — FOCUSING: Prime=GPU (~4.6GB), Core=CPU"""
        return await self._apply_configuration("focusing")

    async def sleep(self) -> dict:
        """SLEEP: Core=CPU, Prime=off"""
        return await self._apply_configuration("sleep")

    async def deep_sleep(self) -> dict:
        """Gear 0 — DEEP SLEEP: Everything unloaded"""
        return await self._apply_configuration("deep_sleep")

    async def parked(self) -> dict:
        """Gear P — PARKED: Core=CPU, GPU empty, ready for clutch"""
        return await self._apply_configuration("parked")

    async def training(self, tier: str = "prime") -> dict:
        """TRAINING: free the target tier's GPU for an external trainer.

        Target tier → UNCONSCIOUS (unloaded so GPU is free)
        Other tiers → SUBCONSCIOUS (CPU/GGUF — still answerable, no GPU)

        GAIA_Project-3b4: sync the lifecycle FSM to MEDITATION **before**
        running the slow tier transitions. The poll loop's
        ``_is_meditation_active`` check then skips auto-reconcile for the
        whole duration — without this, the 15s poll fires mid-transition
        and reloads tiers we just told it to unload, fighting the
        training pin until OOM.
        """
        # 1. Set lifecycle to MEDITATION first — poll loop skip engages.
        lifecycle = await self._sync_lifecycle("training")

        # 2. Apply tier targets.
        results = {}
        for t in self._tiers:
            if t == tier:
                results[t] = await self.set_target(t, ConsciousnessLevel.UNCONSCIOUS)
            else:
                results[t] = await self.set_target(t, ConsciousnessLevel.SUBCONSCIOUS)

        result = {"configuration": f"training_{tier}", "results": results}
        if lifecycle:
            result["lifecycle"] = lifecycle
        return result

    # ── Internal: Tier Probing ────────────────────────────────────────

    async def _probe_tier(self, tier: str):
        """Probe a tier's engine endpoint and update actual state."""
        state = self._tiers[tier]
        endpoint = self._endpoints.get(tier)
        if not endpoint:
            return

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{endpoint}/health")
                if resp.status_code == 200:
                    data = resp.json()
                    state.healthy = True
                    state.last_probe = time.time()

                    # Determine consciousness level from health response
                    # Manager responses: {managed:true, model_loaded:bool, mode:str, backend:str}
                    # GGUF worker responses: {status:"ok"} (no model_loaded field)
                    # Standalone engine: {engine:"gaia", model_loaded:bool, ...}
                    managed = data.get("managed", False)
                    model_loaded = data.get("model_loaded")
                    mode = data.get("mode", "")
                    backend = data.get("backend", "none")
                    worker_pid = data.get("worker_pid")

                    device = data.get("device", "unknown")
                    # uxfh: mode=loading is a load in progress (actual stays
                    # unconscious until it lands); reconcile must wait for it.
                    state.loading = managed and mode == "loading"

                    if managed:
                        # Managed engine — check if worker is active
                        if model_loaded:
                            # The device decides, not the backend: a GGUF
                            # (gaia_cpp) model offloaded to the GPU reports
                            # device "cuda" and is conscious (frlp; also the
                            # listening gear's Core-GGUF-on-GPU, which read as
                            # subconscious and was "reconciled" every poll).
                            if device in ("cuda", "gpu"):
                                state.actual = ConsciousnessLevel.CONSCIOUS
                            elif backend in ("gguf", "cpp") or device == "cpu" or data.get("has_gpu") is False:
                                state.actual = ConsciousnessLevel.SUBCONSCIOUS
                            elif data.get("has_gpu") is True:
                                state.actual = ConsciousnessLevel.CONSCIOUS
                            elif mode == "active":
                                state.actual = ConsciousnessLevel.CONSCIOUS
                            else:
                                # Loaded but can't determine device — assume conscious
                                state.actual = ConsciousnessLevel.CONSCIOUS
                        elif mode == "standby" or model_loaded is False:
                            state.actual = ConsciousnessLevel.UNCONSCIOUS
                        elif worker_pid is not None:
                            # Worker running but mode unclear — probably loading
                            state.actual = ConsciousnessLevel.CONSCIOUS
                        else:
                            state.actual = ConsciousnessLevel.UNCONSCIOUS
                    elif data.get("status") == "ok" and "model_loaded" not in data:
                        # GGUF llama-server health (proxied through manager)
                        # If we get here with status=ok, a worker IS running
                        state.actual = ConsciousnessLevel.SUBCONSCIOUS
                    elif model_loaded:
                        state.actual = ConsciousnessLevel.CONSCIOUS
                    else:
                        state.actual = ConsciousnessLevel.UNCONSCIOUS

                    state.gpu_mb = data.get("vram_mb", 0)
                    state.error = ""
                else:
                    state.healthy = False
                    state.loading = False
                    state.actual = ConsciousnessLevel.UNCONSCIOUS
                    state.error = f"HTTP {resp.status_code}"
        except Exception as e:
            state.loading = False
            state.healthy = False
            state.actual = ConsciousnessLevel.UNCONSCIOUS
            state.error = str(e)[:100]

    # ── Internal: State Transitions ───────────────────────────────────

    async def _transition_tier(
        self, tier: str, from_level: ConsciousnessLevel, to_level: ConsciousnessLevel,
        gpu_freed: Optional[asyncio.Event] = None,
    ) -> dict:
        """Execute a consciousness state transition for a single tier, one at a
        time per tier.

        jykh: the poll loop's auto-reconcile skips a tier that is
        transitioning, but set_target() (awake, focusing, …) did not, so a
        manual /consciousness/awake during a reconcile ran a second load of
        the same tier alongside it. Both checked "already loaded?" before
        either finished, both swapped Core onto the GPU, the single-holder
        invariant broke and Core was left unloaded. The loaders are idempotent
        once serialized — the second sees the model already loaded and does
        nothing — so the lock is the whole fix. (The caller's own from_level
        is kept: re-reading it as "already CONSCIOUS" would send the waiter
        down the unload-then-reload path; and the voice gear relies on its
        deliberate from_level reset to swap NF4↔GGUF.)
        """
        lock = self._tier_locks.setdefault(tier, asyncio.Lock())
        if lock.locked():
            logger.info("Consciousness: %s transition already in flight — waiting for it", tier)
        try:
            async with lock:
                return await self._run_transition(tier, from_level, to_level, gpu_freed)
        finally:
            if gpu_freed is not None:
                gpu_freed.set()   # however it ended, nobody waits on it forever

    async def _run_transition(
        self, tier: str, from_level: ConsciousnessLevel, to_level: ConsciousnessLevel,
        gpu_freed: Optional[asyncio.Event] = None,
    ) -> dict:
        """The transition itself; callers go through _transition_tier.
        gpu_freed is set once this tier has given up the GPU (_apply_targets)."""
        state = self._tiers[tier]
        endpoint = self._endpoints[tier]
        state.transitioning = True
        state.error = ""

        try:
            if to_level == ConsciousnessLevel.UNCONSCIOUS:
                # Unload everything
                return await self._unload_tier(tier, endpoint, state)

            elif to_level == ConsciousnessLevel.SUBCONSCIOUS:
                # Load GGUF on CPU
                # Neural Handoff: capture context before unloading GPU engine
                handoff_context = None
                handoff = from_level == ConsciousnessLevel.CONSCIOUS
                if handoff:
                    handoff_context = await self._capture_context(tier, endpoint)
                # Unload current if anything is loaded
                if from_level in (ConsciousnessLevel.CONSCIOUS, ConsciousnessLevel.SUBCONSCIOUS):
                    unload_result = await self._unload_tier(tier, endpoint, state)
                    if not unload_result.get("ok"):
                        # r2kn: busy abort (drain timeout) must stop the whole
                        # transition — /model/swap below would kill the live
                        # worker the drain just protected.
                        if "busy" in str(unload_result.get("error", "")):
                            return unload_result
                        logger.warning("Unload %s before CPU load returned: %s", tier, unload_result)
                    await self._wait_for_manager_ready(tier, endpoint)
                if gpu_freed is not None and state.actual != ConsciousnessLevel.CONSCIOUS:
                    # Off the GPU. (If the unload failed, the swap below still
                    # replaces the GPU worker; the waiter is released after it.)
                    gpu_freed.set()
                result = await self._load_tier_cpu(tier, endpoint, state)
                # Neural Handoff: replay captured context into the CPU backend.
                # yj81.1: not by default. This is the outgoing copy, and the
                # replay carried no content in the pilot (0/24) while it held
                # the gear back: a 23 s CPU replay delayed the lifecycle sync,
                # so the next turn went to this slow, busy copy.
                if result.get("ok") and handoff:
                    if self._REPLAY_OUTGOING:
                        replayed = await self._replay_context(tier, endpoint) if handoff_context else ""
                    else:
                        replayed = {"result": "skipped_outgoing"} if handoff_context else ""
                    self._note_handoff(state, handoff_context, result, replayed)
                return result

            elif to_level == ConsciousnessLevel.CONSCIOUS:
                # Load safetensors on GPU
                # Neural Handoff the other way (gqqd): what the CPU model was
                # holding is replayed into the GPU model, so coming back up a
                # gear doesn't start cold either.
                handoff_context = None
                handoff = from_level == ConsciousnessLevel.SUBCONSCIOUS
                if handoff:
                    handoff_context = await self._capture_context(tier, endpoint)
                if from_level in (ConsciousnessLevel.CONSCIOUS, ConsciousnessLevel.SUBCONSCIOUS):
                    unload_result = await self._unload_tier(tier, endpoint, state)
                    if not unload_result.get("ok"):
                        if "busy" in str(unload_result.get("error", "")):
                            return unload_result  # r2kn: don't swap-kill a live generation
                        logger.warning("Unload %s before GPU load returned: %s", tier, unload_result)
                    await self._wait_for_manager_ready(tier, endpoint)
                result = await self._load_tier_gpu(tier, endpoint, state)
                if result.get("ok") and handoff:
                    self._note_handoff(state, handoff_context, result,
                                       await self._replay_context(tier, endpoint)
                                       if handoff_context else "")
                if result.get("ok") and result.get("neural_handoff") != "replayed":
                    result["warm_up"] = await self._warm_up(tier, endpoint)
                return result

        except Exception as e:
            state.error = str(e)[:200]
            logger.error("Transition failed for %s: %s", tier, e)
            return {"ok": False, "tier": tier, "error": str(e)}
        finally:
            state.transitioning = False
            await self._probe_tier(tier)

    async def _wait_for_manager_ready(self, tier: str, endpoint: str,
                                       timeout: float = 10.0):
        """Wait for the engine manager to be responsive in standby mode.

        After an unload, the manager needs a moment to finish killing the
        worker and return to standby. This polls /health until we get a
        managed response, ensuring the subsequent /model/load won't hit a
        blocked or unavailable server.
        """
        deadline = asyncio.get_event_loop().time() + timeout
        attempt = 0
        while asyncio.get_event_loop().time() < deadline:
            attempt += 1
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{endpoint}/health")
                    if resp.status_code == 200:
                        data = resp.json()
                        # Manager is ready when it responds with managed=true
                        if data.get("managed"):
                            logger.debug("Manager %s ready after %d attempts (mode=%s)",
                                         tier, attempt, data.get("mode"))
                            return
            except Exception:
                pass
            await asyncio.sleep(0.5)
        logger.warning("Manager %s not confirmed ready after %.0fs — proceeding anyway", tier, timeout)

    async def _drain_before_unload(self, tier: str, endpoint: str,
                                   timeout_s: float = 30.0) -> bool:
        """Drain in-flight inference before an unload (r2kn).

        /model/unload kills the worker unconditionally, cutting any active
        generation mid-stream. The engine manager exposes /inference/drain
        exactly for this: stop accepting new requests, wait for in-flight
        ones. Returns True when it's safe to unload. On drain timeout we
        /inference/resume and report False — the caller aborts the unload
        rather than killing a live generation; the poll loop retries later.
        """
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                health = await client.get(f"{endpoint}/health")
                if health.status_code != 200:
                    return True  # unreachable/unloaded — nothing to drain
                if health.json().get("active_inference", 0) <= 0:
                    return True
        except Exception:
            return True

        logger.info("Unload %s deferred to drain — inference in flight", tier)
        try:
            async with httpx.AsyncClient(timeout=timeout_s + 10.0) as client:
                resp = await client.post(
                    f"{endpoint}/inference/drain",
                    json={"timeout_s": timeout_s},
                )
                if resp.status_code == 200 and resp.json().get("ok"):
                    return True
                # Drain timed out with requests still active — let them live.
                await client.post(f"{endpoint}/inference/resume")
                logger.warning(
                    "Unload %s ABORTED: drain timed out with inference still active",
                    tier,
                )
                return False
        except Exception as e:
            # Engine without drain support (e.g. llama-server) — proceed as before.
            logger.debug("Drain call failed for %s (%s) — proceeding with unload", tier, e)
            return True

    async def _unload_tier(self, tier: str, endpoint: str, state: TierState) -> dict:
        """Unload a tier's model (any state → unconscious)."""
        logger.info("Unloading %s", tier)
        if not await self._drain_before_unload(tier, endpoint):
            return {"ok": False, "tier": tier, "error": "busy: active inference, drain timed out"}
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(f"{endpoint}/model/unload")
                data = resp.json() if resp.status_code in (200, 409) else {}
                # Clear any drain flag left set by _drain_before_unload — the
                # manager doesn't reset it on unload/load, and a stale flag
                # 503s all inference after the next load.
                try:
                    await client.post(f"{endpoint}/inference/resume")
                except Exception:
                    pass
                state.actual = ConsciousnessLevel.UNCONSCIOUS
                state.gpu_mb = 0
                state.ram_mb = 0
                logger.info("Unloaded %s: %s", tier, data.get("message", "ok"))
                return {"ok": True, "tier": tier, "action": "unloaded"}
        except Exception as e:
            logger.warning("Unload %s failed: %s", tier, e)
            return {"ok": False, "tier": tier, "error": str(e)}

    # Default quantization per tier on GPU loads. Without this, 9B+ safetensors
    # OOM on 16 GB VRAM because the engine defaults to BF16. Per-tier so a future
    # Core that's small enough to fit BF16 doesn't get forced to NF4.
    _GPU_QUANTIZE = {
        "prime": "nf4",
        "core": "nf4",
    }

    async def _tier_desired_state(
        self, client: httpx.AsyncClient, endpoint: str, model_path: str, device: str,
    ) -> tuple[bool, dict]:
        """Check whether the engine already has the desired model+device loaded.

        Returns (already_correct, health_data). Callers use this to short-circuit
        load/swap calls when the engine is already in the target state.
        """
        try:
            health = await client.get(f"{endpoint}/health", timeout=5.0)
            if health.status_code != 200:
                return (False, {})
            h = health.json()
            if not h.get("model_loaded"):
                return (False, h)
            # Match on model_path when the engine provides it; match on device
            # regardless. This way, loading /models/core twice is a no-op, but
            # loading /models/core-new or changing CPU→GPU triggers a swap.
            loaded_path = (h.get("model_path") or "").rstrip("/")
            target_path = (model_path or "").rstrip("/")
            loaded_device = h.get("device", "")
            device_match = (
                loaded_device == device
                or (device == "cuda" and loaded_device == "gpu")
                or (device == "gpu" and loaded_device == "cuda")
            )
            path_match = (not target_path) or (loaded_path == target_path)
            return (bool(device_match and path_match), h)
        except Exception:
            return (False, {})

    async def _load_tier_gpu(self, tier: str, endpoint: str, state: TierState) -> dict:
        """Load a tier on GPU (safetensors → conscious).

        Uses /model/swap so that a stale CPU/GGUF worker (or a different
        model) gets unloaded atomically instead of returning 409.
        """
        model = self._gpu_models.get(tier)
        # Voice gear (heo): in the "listening" config, load Core as the GGUF
        # GPU-offloaded build (~3.7GB at GGUF_GPU_LAYERS=33) rather than NF4
        # (~10.5GB), so STT + TTS fit on the GPU at the same time. The GGUF path
        # differs from the NF4 path, so _tier_desired_state triggers a clean
        # swap on BOTH boundaries (NF4->GGUF entering, GGUF->NF4 leaving).
        # NOTE: gaia-core's engine must run with GGUF_GPU_LAYERS=33 (Gemma 4
        # crashes the CUDA graph at full-offload; 33 = all-but-last is stable).
        if tier == "core" and getattr(self, "_active_config", None) == "listening":
            import os as _os
            model = (_os.environ.get("CORE_VOICE_GPU_PATH")
                     or self._cpu_models.get("core") or "/models/core.gguf")
            logger.info("Voice gear: loading Core as GGUF on GPU (%s)", model)
        if not model:
            return {"ok": False, "tier": tier, "error": "no GPU model configured"}

        quantize = self._GPU_QUANTIZE.get(tier, "")
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                already, _ = await self._tier_desired_state(client, endpoint, model, "cuda")
                if already:
                    state.actual = ConsciousnessLevel.CONSCIOUS
                    logger.info("%s already loaded on GPU at %s", tier, model)
                    return {"ok": True, "tier": tier, "action": "already_loaded_gpu"}

                logger.info("Swapping %s to GPU: %s (quantize=%s)", tier, model, quantize or "none")
                payload = {"model": model, "device": "cuda"}
                if quantize:
                    payload["quantize"] = quantize
                resp = await client.post(f"{endpoint}/model/swap", json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("ok"):
                        state.actual = ConsciousnessLevel.CONSCIOUS
                        logger.info("Loaded %s to GPU", tier)
                        return {"ok": True, "tier": tier, "action": "loaded_gpu", "model": model}
                return {"ok": False, "tier": tier, "error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
        except Exception as e:
            return {"ok": False, "tier": tier, "error": str(e)}

    async def _load_tier_cpu(self, tier: str, endpoint: str, state: TierState) -> dict:
        """Load a tier on CPU (GGUF → subconscious).

        Uses /model/swap so an existing GPU/safetensors worker gets unloaded
        cleanly instead of returning 409.
        """
        model = self._cpu_models.get(tier)
        if not model:
            return {"ok": False, "tier": tier, "error": "no GGUF model configured"}

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                already, _ = await self._tier_desired_state(client, endpoint, model, "cpu")
                if already:
                    state.actual = ConsciousnessLevel.SUBCONSCIOUS
                    logger.info("%s already loaded on CPU at %s", tier, model)
                    return {"ok": True, "tier": tier, "action": "already_loaded_cpu"}

                logger.info("Swapping %s to CPU (GGUF): %s", tier, model)
                resp = await client.post(
                    f"{endpoint}/model/swap",
                    json={"model": model, "device": "cpu"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("ok"):
                        state.actual = ConsciousnessLevel.SUBCONSCIOUS
                        logger.info("Loaded %s to CPU (GGUF)", tier)

                        # Auto-load skill adapter if configured
                        adapter_path = self._cpu_adapters.get(tier, "")
                        if adapter_path:
                            await self._load_adapter(tier, endpoint, adapter_path)

                        return {"ok": True, "tier": tier, "action": "loaded_cpu", "model": model}
                return {"ok": False, "tier": tier, "error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
        except Exception as e:
            return {"ok": False, "tier": tier, "error": str(e)}

    async def _load_adapter(self, tier: str, endpoint: str, adapter_path: str) -> None:
        """Load a GGUF LoRA adapter on a tier's engine."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{endpoint}/adapter/load",
                    json={"adapter_path": adapter_path, "scale": self._adapter_scale},
                )
                if resp.status_code == 200 and resp.json().get("ok"):
                    logger.info("Loaded adapter on %s: %s (scale=%.2f)",
                                tier, adapter_path, self._adapter_scale)
                else:
                    logger.warning("Adapter load on %s returned %d: %s",
                                   tier, resp.status_code, resp.text[:100])
        except Exception as e:
            logger.warning("Adapter load on %s failed: %s", tier, e)

    # ── Neural Handoff: Cross-Backend Context Relay ─────────────────────

    # Shared path for context handoff files (inside gaia-shared Docker volume)
    _HANDOFF_DIR = "/shared/kvcache"

    # yj81: the carried text is skipped, not replayed, when it is older
    # than this. Its age is the text's own (when that prompt last ran, as
    # far as can be told), not the capture file's.
    _MAX_TEXT_AGE_S = float(os.environ.get("NEURAL_HANDOFF_MAX_TEXT_AGE_S", "600"))
    # yj81.1: replay into a tier's CPU copy as it leaves the GPU (the old way).
    _REPLAY_OUTGOING = os.environ.get("NEURAL_HANDOFF_REPLAY_OUTGOING", "0") == "1"
    # Where gaia_cpp saves each model's last prompt on release (engine
    # GAIA_CPP_CONTINUITY_DIR); read only, to date a restored text.
    _CONTINUITY_DIR = os.environ.get("GAIA_CPP_CONTINUITY_DIR", "/shared/kv_states/continuity")
    _TEXT_SEEN_MAX = 32

    @staticmethod
    def _note_handoff(state: "TierState", captured: Optional[dict], result: dict,
                      replayed) -> None:
        """Record how the Neural Handoff across this gear shift went (gqqd).
        replayed: what _replay_context returned: a dict with "result" and the
        replay's usage, or (older callers) the bare result string.

        yj81: "tokens" is the carried text's own length, as the replay read it
        (usage.prompt_tokens), and "cached_prefix_tokens" how much of it the
        new model already held; the capture's prefix_tokens is the old
        model's live KV (seq 0), kept as "live_kv_tokens" for what it is."""
        info = dict(replayed) if isinstance(replayed, dict) else {"result": replayed or ""}
        if captured is None:
            outcome = "capture_failed"
        elif not captured:
            outcome = "nothing_held"
        else:
            outcome = info.get("result") or "replay_failed"
        result["neural_handoff"] = outcome
        rec = {"at": time.time(), "result": outcome,
               "tokens": info.get("prompt_tokens"),
               "cached_prefix_tokens": info.get("cached_prefix_tokens"),
               "live_kv_tokens": int((captured or {}).get("prefix_tokens", 0) or 0)}
        for k in ("text_age_s", "text_age_from", "source", "backend", "elapsed_s"):
            if info.get(k) is not None:
                rec[k] = info[k]
        state.last_handoff = rec
        log = logger.info if outcome in ("replayed", "nothing_held", "own_prefix",
                                         "skipped_stale", "skipped_outgoing") else logger.warning
        log("Neural Handoff for %s: %s (text %s tok, %s already cached, text age %s)",
            state.tier, outcome, rec["tokens"], rec["cached_prefix_tokens"],
            f"{rec['text_age_s']:.0f}s" if rec.get("text_age_s") is not None else "?")

    @staticmethod
    def _text_hash(text: str) -> str:
        import hashlib
        return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]

    def _text_last_ran(self, text: str, data: dict, seen: Dict[str, float],
                       now: float) -> tuple:
        """When the carried text last ran, as far as can be told (yj81, bug 1).

        The engine's export doesn't say (gaia_cpp keeps the prompt, not its
        time, and restores days-old .prompt.txt as if current), so:
        1. the export's own "prompt_at", if an engine sends one;
        2. the first time this exact text was captured before (kept in the
           handoff file): it existed then, so it is at least that old;
        3. the mtime of a saved continuity .prompt.txt holding this exact text
           (read before the unload rewrites it): it existed when saved.
        Returns (timestamp, which). New text with no engine time counts as
        current: a conversation prompt changes every turn."""
        at = data.get("prompt_at")
        if isinstance(at, (int, float)) and at > 0:
            return float(at), "engine"
        best, which = now, "new_text"
        h = self._text_hash(text)
        if h in seen and seen[h] < best:
            best, which = float(seen[h]), "seen_before"
        try:
            d = Path(self._CONTINUITY_DIR)
            if d.is_dir():
                size = len(text.encode("utf-8", "replace"))
                for f in d.glob("*.prompt.txt"):
                    st = f.stat()
                    if st.st_size == size and st.st_mtime < best \
                            and f.read_text(encoding="utf-8", errors="replace") == text:
                        best, which = st.st_mtime, "continuity_file"
        except OSError:
            pass
        return best, which

    async def _capture_context(self, tier: str, endpoint: str) -> Optional[dict]:
        """Capture the engine's context before a gear shift unloads it.

        Calls the GAIA Engine /cache/export_context endpoint to retrieve
        the raw segment text. This text is backend-agnostic and can be
        replayed into any inference backend to warm its KV cache.

        Returns the context dict, {} if the engine holds nothing to carry, or
        None if the capture failed.
        """
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(f"{endpoint}/cache/export_context")
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("ok") and (data.get("prefix_tokens", 0) > 0 or data.get("prefix_text")):
                        # Persist to shared volume for the CPU backend to pick up
                        handoff_path = Path(self._HANDOFF_DIR) / tier / "handoff_context.json"
                        handoff_path.parent.mkdir(parents=True, exist_ok=True)
                        now = time.time()
                        text = data.get("prefix_text") or ""
                        seen: Dict[str, float] = {}
                        try:   # texts captured before, and when first seen (yj81)
                            seen = {k: float(v) for k, v in (json.loads(
                                handoff_path.read_text()).get("text_seen") or {}).items()}
                        except Exception:
                            seen = {}
                        text_at, text_from = self._text_last_ran(text, data, seen, now) \
                            if text else (now, "no_text")
                        if text:
                            h = self._text_hash(text)
                            seen[h] = min(seen.get(h, now), text_at)
                            seen = dict(sorted(seen.items(), key=lambda kv: kv[1])[-self._TEXT_SEEN_MAX:])
                        handoff_path.write_text(json.dumps({
                            "segments": data["segments"],
                            "prefix_text": data["prefix_text"],
                            "prefix_tokens": data["prefix_tokens"],
                            "captured_at": now,
                            "text_at": text_at,
                            "text_at_from": text_from,
                            "from_backend": data.get("source", "gaia_engine"),
                            "text_seen": seen,
                        }, indent=2))
                        logger.info(
                            "Neural Handoff: captured %d tokens (%d segments) from %s → %s",
                            data["prefix_tokens"], data["segment_count"],
                            tier, str(handoff_path),
                        )
                        return data
                    else:
                        logger.info("Neural Handoff: %s holds no context to carry", tier)
                        return {}
                else:
                    logger.warning("Neural Handoff: export_context returned %d for %s", resp.status_code, tier)
        except Exception as e:
            logger.warning("Neural Handoff: context capture failed for %s: %s", tier, e)
        return None

    async def _replay_context(self, tier: str, endpoint: str) -> dict:
        """Carry the captured context into the newly loaded model.

        gaia_cpp (and llama-server): the context text is prefilled with a
        one-token completion, warming the KV for the next turn's shared
        prefix. The torch engine keeps its context as named prefix segments
        and persists them itself: segments captured from a torch engine are
        set with /cache/update; text from gaia_cpp has nothing it can use,
        so its own restored prefix stands ("own_prefix", not a failure).

        Returns a dict: "result" is "replayed", "own_prefix", "skipped_stale"
        or "replay_failed"; after a text replay it carries the replay's usage
        (prompt_tokens = the carried text's own length, cached_prefix_tokens =
        how much of it the new model already held; yj81), and the text's age.
        """
        out: dict = {"result": "replay_failed"}
        handoff_path = Path(self._HANDOFF_DIR) / tier / "handoff_context.json"
        if not handoff_path.exists():
            logger.warning("Neural Handoff: no context file for %s at %s", tier, handoff_path)
            return out
        try:
            context = json.loads(handoff_path.read_text())
            prefix_text = context.get("prefix_text", "")
            segments = context.get("segments") or {}
            now = time.time()
            out["source"] = context.get("from_backend")
            age = now - context.get("captured_at", 0)
            if age > 600:   # the capture file itself is left over from another shift
                logger.info("Neural Handoff: capture for %s is %.0fs old, skipping replay", tier, age)
                out["result"] = "skipped_stale"
                out["text_age_from"] = "capture_file"
                out["text_age_s"] = round(age, 1)
                return out
            # yj81 (bug 1): the text's own age, not the capture's. A capture
            # file written a second ago can hold a prompt that last ran days
            # ago (gaia_cpp restores .prompt.txt at load).
            text_age = now - float(context.get("text_at") or context.get("captured_at") or 0)
            out["text_age_s"] = round(text_age, 1)
            out["text_age_from"] = context.get("text_at_from") or "capture_file"
            if prefix_text.strip() and text_age > self._MAX_TEXT_AGE_S:
                logger.info("Neural Handoff: %s's carried text last ran %.0fs ago (> %.0fs, by %s), "
                            "skipping replay", tier, text_age, self._MAX_TEXT_AGE_S,
                            out["text_age_from"])
                out["result"] = "skipped_stale"
                return out
            async with httpx.AsyncClient(timeout=60.0) as client:
                backend = ""
                try:
                    backend = (await client.get(f"{endpoint}/health")).json().get("backend", "")
                except Exception:
                    pass
                out["backend"] = backend or None
                if backend == "engine":   # torch worker: segments or its own prefix
                    if not segments:
                        logger.info("Neural Handoff: %s's torch engine keeps its own persisted prefix", tier)
                        out["result"] = "own_prefix"
                        return out
                    resp = await client.post(f"{endpoint}/cache/update", json=segments)
                    ok = resp.status_code == 200
                    logger.info("Neural Handoff: %s %d segment(s) into %s's torch engine",
                                "set" if ok else "could not set", len(segments), tier)
                    out["result"] = "replayed" if ok else "replay_failed"
                    return out
                if not prefix_text.strip():
                    return out
                t0 = time.monotonic()
                resp = await client.post(
                    f"{endpoint}/v1/completions",
                    json={"prompt": prefix_text, "max_tokens": 1, "temperature": 0.0},
                )
                out["elapsed_s"] = round(time.monotonic() - t0, 2)
                if resp.status_code == 200:
                    usage = {}
                    try:
                        usage = (resp.json() or {}).get("usage") or {}
                    except Exception:
                        usage = {}
                    for k in ("prompt_tokens", "cached_prefix_tokens"):
                        if isinstance(usage.get(k), (int, float)):
                            out[k] = int(usage[k])
                    logger.info("Neural Handoff: replayed into %s (%s): prompt_tokens=%s "
                                "cached_prefix_tokens=%s in %.1fs; text %.0fs old (%s)",
                                tier, backend or "?", out.get("prompt_tokens"),
                                out.get("cached_prefix_tokens"), out["elapsed_s"],
                                text_age, out["text_age_from"])
                    out["result"] = "replayed"
                    return out
                logger.warning("Neural Handoff: replay failed for %s (HTTP %d): %s",
                               tier, resp.status_code, resp.text[:200])
        except Exception as e:
            logger.warning("Neural Handoff: replay failed for %s: %s", tier, e)
        out["result"] = "replay_failed"
        return out

    # yj81.1: one throwaway generation after a GPU load, before the gear is
    # released, so her first turn there doesn't pay the first request's
    # warm-up (~0.9 s on Prime, timed trace 2026-12-27). Long enough for the
    # batched prefill kernels (llama.cpp switches above ~32 tokens); not
    # marked continuity, so the state a shift carries is untouched.
    _WARM_UP_PROMPT = "The quiet morning light came over the hills. " * 40

    async def _warm_up(self, tier: str, endpoint: str) -> dict:
        out = {"result": "warm_up_failed"}
        try:
            t0 = time.monotonic()
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{endpoint}/v1/completions",
                    json={"prompt": self._WARM_UP_PROMPT, "max_tokens": 1, "temperature": 0.0},
                )
            out["elapsed_s"] = round(time.monotonic() - t0, 2)
            if resp.status_code == 200:
                out["result"] = "warmed"
                logger.info("Warm-up after GPU load for %s: %.2fs", tier, out["elapsed_s"])
            else:
                logger.warning("Warm-up after GPU load for %s: HTTP %d", tier, resp.status_code)
        except Exception as e:
            logger.warning("Warm-up after GPU load for %s failed (non-fatal): %s", tier, e)
        return out

    async def _notify_core_refresh_pool(self):
        """Tell gaia-core to clear stale GPU model entries from its pool.

        Non-blocking — if Core is unreachable we log and continue.
        """
        core_endpoint = self._endpoints.get("core", "").replace(":8092", ":6415")
        if not core_endpoint:
            # Fallback: use the service endpoint from config
            try:
                from gaia_common.config import Config
                core_endpoint = Config.get_instance().get_endpoint("core")
            except Exception:
                core_endpoint = "http://gaia-core:6415"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(f"{core_endpoint}/refresh_pool")
                if resp.status_code == 200:
                    data = resp.json()
                    removed = data.get("removed", {})
                    if removed:
                        logger.info("Core model pool refreshed: removed %s", list(removed.keys()))
                    else:
                        logger.debug("Core model pool refresh: no stale entries")
                else:
                    logger.debug("Core /refresh_pool returned %d", resp.status_code)
        except Exception as e:
            logger.debug("Core /refresh_pool call failed (non-blocking): %s", e)

    # ── Internal: Continuous Poll ─────────────────────────────────────

    async def _keep_gpu_file_warm(self, now: Optional[float] = None) -> Optional[dict]:
        """yj81.1 (b): while Core isn't on the GPU, keep the file a wake loads
        in the page cache (warm_keep). Not during training (checked by the
        caller) and at most every WARM_GPU_FILE_EVERY_S."""
        from gaia_orchestrator import warm_keep
        now = time.time() if now is None else now
        core = self._tiers.get("core")
        if (not warm_keep.enabled() or core is None
                or core.actual == ConsciousnessLevel.CONSCIOUS
                or now - self._warm_last < warm_keep.every_s()):
            return None
        if self._warm_task is not None and not self._warm_task.done():
            return None                 # a refill is still reading
        self._warm_last = now

        async def _run(path=self._gpu_models.get("core", "")):
            res = await asyncio.to_thread(warm_keep.warm, path)
            (logger.info if res.get("ok") and res.get("read_mb") else logger.debug)(
                "Warm-keep core GPU file: %s", res)
            return res

        # off the poll loop: a cold refill reads ~9 GB
        self._warm_task = asyncio.ensure_future(_run())
        return {"started": True}

    def _is_meditation_active(self) -> bool:
        """Check if the lifecycle FSM is in MEDITATION (study owns GPU).

        During MEDITATION, tiers are intentionally unloaded. Auto-reconcile
        must NOT reload them or it will fight with training for VRAM.
        """
        if not self._lifecycle_machine:
            return False
        try:
            from gaia_common.lifecycle.states import LifecycleState
            current = self._lifecycle_machine._snapshot.state
            if isinstance(current, str):
                current = LifecycleState(current)
            return current == LifecycleState.MEDITATION
        except Exception:
            return False

    # Matrix level → TIER_EXPECTATIONS device string
    _LEVEL_TO_DEVICE = {
        ConsciousnessLevel.CONSCIOUS: "gpu",
        ConsciousnessLevel.SUBCONSCIOUS: "cpu",
        ConsciousnessLevel.UNCONSCIOUS: "unloaded",
    }

    def _infer_lifecycle_from_placement(self):
        """Gear implied by actual tier placement (boot default for CPU-only is PARKED)."""
        from gaia_common.lifecycle.states import LifecycleState
        if self._tiers["prime"].actual == ConsciousnessLevel.CONSCIOUS:
            return LifecycleState.FOCUSING
        core = self._tiers["core"].actual
        if core == ConsciousnessLevel.CONSCIOUS:
            return LifecycleState.AWAKE
        if core == ConsciousnessLevel.SUBCONSCIOUS:
            return LifecycleState.PARKED
        return LifecycleState.DEEP_SLEEP

    async def _verify_boot_lifecycle_label(self) -> None:
        """One-shot boot check (8xr4.14): once the matrix has settled, relabel a
        persisted gear whose REQUIRED tiers contradict actual placement.

        Observed: Arch persisted 'focusing'; the WSL boot loaded the 'parked'
        preset (Core CPU, Prime unloaded) but kept the 'focusing' label, so
        gaia-core routed turns to an unloaded Prime and fell back to Groq.
        A persisted gear that still matches reality (e.g. orchestrator restart
        while AWAKE) is kept.
        """
        if self._boot_label_verified or not self._lifecycle_machine:
            return
        # Wait for first settle: every real tier at target, healthy, idle.
        if not all(s.ok for s in self._tiers.values()):
            return
        self._boot_label_verified = True
        try:
            from gaia_common.lifecycle.states import LifecycleState, TIER_EXPECTATIONS
            current = self._lifecycle_machine._snapshot.state
            if isinstance(current, str):
                current = LifecycleState(current)
            if current == LifecycleState.MEDITATION:
                return
            if current == LifecycleState.TRANSITIONING:
                # bbfw: a shift saved mid-clutch before shutdown. No transition
                # runs in this new process, and TRANSITIONING accepts no
                # triggers, so the label would hold her parked for good
                # (2026-11-15: /gpu/wake -> "Valid: []").
                if getattr(self._lifecycle_machine, "transition_in_flight", False):
                    self._boot_label_verified = False  # a real shift; check after it
                    return
                violated = ["transition"]
                detail = "no transition in flight"
            else:
                violated = [
                    tier for tier, exp in TIER_EXPECTATIONS.get(current, {}).items()
                    if exp.required and tier in self._tiers
                    and self._LEVEL_TO_DEVICE[self._tiers[tier].actual] != exp.device
                ]
                detail = ", ".join(f"{t}={self._tiers[t].actual.name}" for t in violated)
            if not violated:
                return
            inferred = self._infer_lifecycle_from_placement()
            logger.warning(
                "Boot check: persisted lifecycle '%s' contradicts placement (%s) — relabeling to '%s'",
                current.value, detail, inferred.value,
            )
            await self._lifecycle_machine.set_state_external(
                target=inferred,
                reason=f"boot_verify: persisted {current.value} contradicted by placement",
            )
            # rm08: she was awake before this boot, and now reads parked. Go on
            # into the resting gear as a wake would; 2026-11-10 she sat parked
            # until an explicit /consciousness/awake. (gaia-core's startup wake
            # had run while the label still read 'focusing', so it did nothing.)
            # A shift saved mid-clutch means she was up and running too.
            if inferred == LifecycleState.PARKED and current in (
                    LifecycleState.AWAKE, LifecycleState.FOCUSING, LifecycleState.LISTENING,
                    LifecycleState.TRANSITIONING):
                from gaia_common.utils.maintenance import is_maintenance_active
                if is_maintenance_active():
                    logger.info("Boot check: maintenance mode, staying parked")
                    return
                from gaia_common.lifecycle.states import TransitionTrigger
                result = await self._lifecycle_machine.transition(
                    TransitionTrigger.WAKE_SIGNAL, reason="boot_verify: back to the resting gear")
                logger.info("Boot check: wake into the resting gear -> %s",
                            getattr(result, "to_state", result))
        except Exception as e:
            logger.warning("Boot lifecycle label check failed: %s", e)

    async def _poll_loop(self, interval: float):
        """Continuously probe tiers, validate matrix, and auto-reconcile drift."""
        while True:
            try:
                await self.probe_all()

                # Skip auto-reconcile during MEDITATION — tiers are intentionally
                # unloaded while Study owns the GPU for training.
                if self._is_meditation_active():
                    logger.debug("Consciousness poll: MEDITATION active — skipping auto-reconcile")
                    await asyncio.sleep(interval)
                    continue

                # yirf: skip auto-reconcile while a lifecycle transition is
                # executing — the transition is the only judge of tier
                # placement until it completes. Without this, the poll's
                # mismatch upshift raced a finishing transition and re-woke
                # tiers the gear had just parked (observed 2026-07-16).
                if self._lifecycle_machine is not None and \
                        getattr(self._lifecycle_machine, "transition_in_flight", False):
                    logger.debug("Consciousness poll: lifecycle transition in flight — standing down")
                    await asyncio.sleep(interval)
                    continue

                await self._keep_gpu_file_warm()

                # Auto-reconcile: if target != actual, transition the tier.
                # Handles both upshifts (load) and downshifts (unload/demote).
                #
                # RESPECT MANUAL LOADS: if actual > target (user manually
                # upgraded a tier beyond the configured preset), promote the
                # TARGET to match the actual rather than demoting. This lets
                # users manually load GPU models without the matrix unloading
                # them every 10 seconds. Explicit downshift requests
                # (apply_configuration) will still work normally.
                for tier, state in self._tiers.items():
                    if state.ok or state.transitioning:
                        continue
                    if state.loading:
                        # uxfh: 2026-11-10 this poll swapped in its own model
                        # mid-load and the first load's timeout then killed it.
                        logger.info("Consciousness poll: %s is loading — waiting", tier)
                        continue
                    if state.target != state.actual and state.healthy:
                        if state.actual > state.target:
                            # Manual upgrade detected — promote target to match
                            logger.info(
                                "Manual upgrade detected: %s actual=%s > target=%s — promoting target to match",
                                tier, state.actual.name, state.target.name,
                            )
                            state.target = state.actual
                            continue
                        direction = "up"
                        logger.warning(
                            "Matrix mismatch: %s target=%s actual=%s — auto-reconciling (%sshift)",
                            tier, state.target.name, state.actual.name, direction,
                        )
                        try:
                            result = await self._transition_tier(
                                tier, state.actual, state.target,
                            )
                            if result.get("ok"):
                                logger.info("Auto-reconciled %s → %s (%sshift)", tier, state.target.name, direction)
                            else:
                                logger.warning("Auto-reconcile %s failed: %s", tier, result.get("error", ""))
                        except Exception as e:
                            logger.warning("Auto-reconcile %s error: %s", tier, e)
                    elif not state.ok and not state.transitioning:
                        logger.warning(
                            "Matrix mismatch: %s target=%s actual=%s healthy=%s error=%s",
                            tier, state.target.name, state.actual.name,
                            state.healthy, state.error[:50] if state.error else ""
                        )

                await self._verify_boot_lifecycle_label()
            except Exception as e:
                logger.debug("Poll error: %s", e)
            await asyncio.sleep(interval)
