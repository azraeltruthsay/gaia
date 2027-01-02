"""
GAIA Orchestrator - FastAPI Application.

Central coordination service for GPU resources and container lifecycle.
"""

import asyncio
import json
import logging
import os
import re
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator, model_validator

from .config import get_config
from .state import get_state_manager, StateManager
from .models.schemas import (
    GPUStatus,
    GPUOwner,
    GPUAcquireRequest,
    GPUAcquireResponse,
    ContainerStatus,
    ContainerStartRequest,
    ContainerSwapRequest,
    HandoffRequest,
    HandoffStatus,
    HandoffType,
    OracleNotification,
    Notification,
    NotificationType,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("GAIA.Orchestrator")

# Suppress health check access log spam
try:
    from gaia_common.utils import install_health_check_filter
    install_health_check_filter()
except ImportError:
    pass  # gaia_common not available

# Global references
_state_manager: Optional[StateManager] = None
_gpu_manager = None
_docker_manager = None
_handoff_manager = None
_notification_manager = None
_health_watchdog = None
_gpu_lock = asyncio.Lock()
_watch_manager = None
_tier_router = None
_lifecycle_machine = None
_consciousness_matrix = None
_host_bridge = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    global _state_manager, _gpu_manager, _docker_manager, _handoff_manager, _notification_manager, _health_watchdog

    logger.info("GAIA Orchestrator starting up...")
    config = get_config()

    # Initialize state manager
    _state_manager = await get_state_manager()
    logger.info(f"State persistence initialized at {config.state_dir}")

    # Initialize managers (lazy imports to avoid circular deps)
    try:
        from .gpu_manager import GPUManager
        _gpu_manager = GPUManager(_state_manager)
        logger.info("GPU manager initialized")
    except ImportError:
        logger.warning("GPU manager not available yet")

    try:
        from .docker_manager import DockerManager
        _docker_manager = DockerManager(_state_manager)
        logger.info("Docker manager initialized")
    except ImportError:
        logger.warning("Docker manager not available yet")

    try:
        from .handoff_manager import HandoffManager
        _handoff_manager = HandoffManager(_state_manager, _gpu_manager)
        logger.info("Handoff manager initialized")
    except ImportError:
        logger.warning("Handoff manager not available yet")

    try:
        global _watch_manager
        from .watch_manager import WatchManager
        _watch_manager = WatchManager(_state_manager, _gpu_manager)
        logger.info("Watch rotation manager initialized")
    except ImportError:
        logger.warning("Watch rotation manager not available yet")

    try:
        from .notification_manager import NotificationManager
        _notification_manager = NotificationManager()
        logger.info("Notification manager initialized")
    except ImportError:
        logger.warning("Notification manager not available yet")

    # Start health watchdog (polls gaia-core + gaia-prime every 30s)
    try:
        from .health_watchdog import HealthWatchdog
        _health_watchdog = HealthWatchdog(notification_manager=_notification_manager)
        await _health_watchdog.start()
        logger.info("Health watchdog started")
    except ImportError:
        logger.warning("Health watchdog not available yet")

    # Initialize lifecycle state machine (must be before tier router)
    try:
        global _lifecycle_machine
        from .lifecycle_machine import LifecycleMachine
        _lifecycle_machine = LifecycleMachine(_state_manager)
        # yirf: VRAM preflight + tenant negotiation need GPU + docker access
        _lifecycle_machine.set_resource_managers(
            gpu_manager=_gpu_manager, docker_manager=_docker_manager)
        await _lifecycle_machine.load_persisted_state()
        # Don't reconcile during startup — it can block for minutes loading models.
        # The periodic reconcile loop (line 183) handles this after startup.
        logger.info("Lifecycle state machine initialized: %s", _lifecycle_machine._snapshot.state)
    except Exception:
        logger.warning("Lifecycle state machine initialization failed", exc_info=True)

    # Initialize tier router (auto-handoff, delegates to lifecycle when available)
    try:
        global _tier_router
        from .tier_router import TierRouter
        _tier_router = TierRouter(_state_manager, lifecycle_machine=_lifecycle_machine)
        logger.info("Tier router initialized")
    except ImportError:
        logger.warning("Tier router not available yet")

    # Initialize consciousness matrix
    try:
        global _consciousness_matrix
        from .consciousness_matrix import ConsciousnessMatrix
        _consciousness_matrix = ConsciousnessMatrix(
            lifecycle_machine=_lifecycle_machine,
        )

        # Wire the clutch: lifecycle machine delegates execution to consciousness matrix
        if _lifecycle_machine:
            _lifecycle_machine.set_consciousness_matrix(_consciousness_matrix)

        # Probe and poll start asynchronously — don't block startup.
        # The consciousness matrix poll is the SINGLE reconcile loop (15s).
        await _consciousness_matrix.start_continuous_poll(interval=15.0)
        logger.info("Consciousness matrix initialized (clutch architecture active): %s",
                     {t: s["actual"] for t, s in _consciousness_matrix.get_matrix().items()})
    except Exception:
        logger.warning("Consciousness matrix initialization failed", exc_info=True)

    # Host bridge (8xr4.28): the Windows helper's holds, notices and requests.
    try:
        global _host_bridge
        _host_bridge = _make_host_bridge(config)
        logger.info("Host bridge initialized")
    except Exception:
        logger.warning("Host bridge initialization failed", exc_info=True)

    # Start periodic container status refresh
    _container_poll_task = None
    if _docker_manager and _state_manager:
        async def _container_poll_loop():
            await asyncio.sleep(10)  # Initial delay
            while True:
                try:
                    status = await _docker_manager.get_status()
                    await _state_manager.update_container_status(status)
                except Exception:
                    logger.debug("Container status poll failed", exc_info=True)
                await asyncio.sleep(30)  # Every 30 seconds

        _container_poll_task = asyncio.create_task(_container_poll_loop())
        logger.info("Container status poll started (30s interval)")

    # NOTE: No separate lifecycle reconcile loop. The consciousness matrix's
    # 15s poll loop is the single reconcile authority. Manual reconcile is
    # still available via POST /lifecycle/reconcile.

    logger.info("GAIA Orchestrator ready")
    yield

    # Shutdown
    logger.info("GAIA Orchestrator shutting down...")
    if _container_poll_task and not _container_poll_task.done():
        _container_poll_task.cancel()
    # NOTE: _lifecycle_reconcile_task removed — CM poll is the single reconcile authority
    if _health_watchdog:
        await _health_watchdog.stop()
    if _state_manager:
        await _state_manager.save()


app = FastAPI(
    title="GAIA Orchestrator",
    description="GPU and Container Lifecycle Coordination Service",
    version="0.1.0",
    lifespan=lifespan,
)

# Service signatures on every route but /health and /status
# (SERVICE_AUTH_MODE log|enforce, default log). The host bridge (/host/*)
# keeps its own X-Host-Bridge-Token check. Outbound calls to gaia-* are signed.
try:
    from gaia_common.utils.service_auth import AuthMiddleware, install_outbound_signing
    app.add_middleware(AuthMiddleware, public_paths={"/health", "/status"},
                       exempt_paths={"/host"}, legacy_open=True,
                       service="gaia-orchestrator")
    install_outbound_signing()
except ImportError:
    logger.warning("service auth unavailable; orchestrator routes are unchecked")

# Host header allowlist, outermost (TRUSTED_HOST_MODE=log|enforce).
try:
    from gaia_common.utils.trusted_host import install as _install_trusted_host
    _install_trusted_host(app, "gaia-orchestrator")
except ImportError:
    pass


# =============================================================================
# Health & Status Endpoints
# =============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint for container orchestration."""
    return JSONResponse(
        status_code=200,
        content={
            "status": "healthy",
            "service": "gaia-orchestrator",
        }
    )


@app.get("/")
async def root():
    """Root endpoint with API overview."""
    return {
        "service": "gaia-orchestrator",
        "description": "GAIA GPU and Container Lifecycle Coordination",
        "version": "0.1.0",
        "endpoints": {
            "health": "/health",
            "gpu": {
                "status": "GET /gpu/status",
                "acquire": "POST /gpu/acquire",
                "release": "POST /gpu/release",
                "wait": "POST /gpu/wait",
            },
            "containers": {
                "status": "GET /containers/status",
                "live_stop": "POST /containers/live/stop",
                "live_start": "POST /containers/live/start",
                "candidate_stop": "POST /containers/candidate/stop",
                "candidate_start": "POST /containers/candidate/start",
                "swap": "POST /containers/swap",
            },
            "sleep": {
                "gpu_sleep": "POST /gpu/sleep",
                "gpu_wake": "POST /gpu/wake",
            },
            "handoff": {
                "prime_to_study": "POST /handoff/prime-to-study",
                "study_to_prime": "POST /handoff/study-to-prime",
                "status": "GET /handoff/{handoff_id}/status",
            },
            "training": {
                "status": "GET /training/status",
                "validate": "POST /training/validate",
                "kill": "POST /training/kill",
            },
            "consciousness": {
                "matrix": "GET /consciousness/matrix",
                "gear": "GET /consciousness/gear",
                "park": "POST /consciousness/park",
                "awake": "POST /consciousness/awake",
                "focusing": "POST /consciousness/focusing",
            },
            "watch": {
                "state": "GET /watch/state",
                "focus": "POST /watch/focus",
                "idle": "POST /watch/idle",
            },
            "notifications": {
                "oracle_fallback": "POST /notify/oracle-fallback",
                "websocket": "WS /ws/notifications",
            },
        }
    }


@app.get("/status")
async def get_status():
    """Get complete orchestrator status."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    state = _state_manager.state

    # Build GPU owner string from watch state
    watch = state.watch
    gpu_tiers = [f"{n}({t.vram_mb}MB)" for n, t in watch.tiers.items()
                 if t.device.value.startswith("gpu")]
    gpu_owner = " + ".join(gpu_tiers) if gpu_tiers else "--"
    gpu_state = watch.gpu_state.value
    # vram_external/vram_tenants surface what the legacy watch fields can't
    # see at all: VRAM held by containers outside the tracked tiers (e.g. a
    # GPU tenant like gaia-prime-candidate's vLLM). Without this, /status can
    # read "all tiers unloaded" while several GB sit resident and unexplained
    # (seen 2026-11-12: watch showed 0MB everywhere, nvidia-smi showed ~8GB).
    vram_external_mb = None
    vram_actual_used_mb = None
    vram_tenants: list = []
    gpu_holders: list = []
    # yfr8: the watch rotation's own fields went stale (gpu_state 'focusing'
    # while awake with Core on the GPU; Prime at 0 MB and the nano alias listed
    # as holders). The lifecycle machine is the source of truth for both.
    if _lifecycle_machine is not None:
        try:
            snap = await _lifecycle_machine.get_snapshot()
            life = getattr(snap.state, "value", str(snap.state)).lower()
            gpu_state = {"focusing": "focusing", "transitioning": "transitioning"}.get(life, "idle")
            held = [f"{name}({t.vram_mb}MB)" for name, t in (snap.tiers or {}).items()
                    if str(getattr(t, "device", "")).lower().endswith("gpu")
                    and getattr(t, "model_loaded", False)]
            gpu_owner = " + ".join(held) if held else "--"
            vram_external_mb = snap.vram_external_mb
            vram_actual_used_mb = snap.vram_actual_used_mb
            vram_tenants = snap.vram_tenants
            gpu_holders = snap.gpu_holders
        except Exception:
            logger.debug("status: lifecycle snapshot unavailable; watch fields used", exc_info=True)

    return {
        "service": "gaia-orchestrator",
        "status": "operational",
        "gpu": state.gpu.model_dump(),
        "gpu_owner": gpu_owner,
        "gpu_state": gpu_state,
        "vram_actual_used_mb": vram_actual_used_mb,
        "vram_external_mb": vram_external_mb,
        "vram_tenants": vram_tenants,
        "gpu_holders": gpu_holders,
        "watch": {n: {"device": t.device.value, "vram_mb": t.vram_mb}
                  for n, t in watch.tiers.items()},
        "containers": state.containers.model_dump(),
        "active_handoff": state.active_handoff.model_dump() if state.active_handoff else None,
        "last_updated": state.last_updated.isoformat(),
    }


# =============================================================================
# GPU Management Endpoints
# =============================================================================

@app.get("/gpu/status")
async def get_gpu_status() -> GPUStatus:
    """Get current GPU ownership status."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    gpu_status = await _state_manager.get_gpu_status()

    # If GPU manager is available, enrich with memory info
    if _gpu_manager:
        try:
            memory_info = await _gpu_manager.get_memory_info()
            gpu_status.memory = memory_info
        except Exception as e:
            logger.warning(f"Could not get GPU memory info: {e}")

    return gpu_status


async def _acquire_gpu_inner(request: GPUAcquireRequest) -> GPUAcquireResponse:
    """Core GPU acquire logic (must be called under _gpu_lock)."""
    current = await _state_manager.get_gpu_status()

    # If already owned by someone else, queue the request
    if current.owner != GPUOwner.NONE and current.owner != request.requester:
        position = await _state_manager.add_to_gpu_queue(request.requester.value)
        return GPUAcquireResponse(
            success=False,
            message=f"GPU owned by {current.owner.value}, queued at position {position}",
            queue_position=position,
        )

    # Grant ownership
    import uuid
    lease_id = str(uuid.uuid4())
    await _state_manager.set_gpu_owner(request.requester, lease_id, request.reason)

    logger.info(f"GPU acquired by {request.requester.value} (lease: {lease_id[:8]}...)")

    return GPUAcquireResponse(
        success=True,
        lease_id=lease_id,
        message=f"GPU ownership granted to {request.requester.value}",
    )


@app.post("/gpu/acquire")
async def acquire_gpu(request: GPUAcquireRequest) -> GPUAcquireResponse:
    """Request GPU ownership."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    async with _gpu_lock:
        return await _acquire_gpu_inner(request)


@app.post("/gpu/release")
async def release_gpu(lease_id: Optional[str] = None):
    """Release GPU ownership."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    async with _gpu_lock:
        current = await _state_manager.get_gpu_status()

        # Validate lease if provided
        if lease_id and current.lease_id and lease_id != current.lease_id:
            raise HTTPException(
                status_code=403,
                detail="Invalid lease ID - cannot release GPU owned by another process"
            )

        previous_owner = current.owner
        await _state_manager.release_gpu()

        logger.info(f"GPU released by {previous_owner.value}")

        # Check if anyone is waiting in queue
        if current.queue:
            next_requester = current.queue[0]
            await _state_manager.remove_from_gpu_queue(next_requester)
            # Note: The waiting process should be polling /gpu/status or /gpu/wait

        return {
            "success": True,
            "message": f"GPU released by {previous_owner.value}",
            "queue_length": len(current.queue),
        }


@app.post("/gpu/wait")
async def wait_for_gpu(request: GPUAcquireRequest) -> GPUAcquireResponse:
    """Wait for GPU to become available, then acquire it."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    import asyncio

    timeout = request.timeout_seconds
    poll_interval = 1.0
    elapsed = 0.0

    while elapsed < timeout:
        current = await _state_manager.get_gpu_status()

        if current.owner == GPUOwner.NONE:
            # GPU is free, try to acquire under lock
            async with _gpu_lock:
                return await _acquire_gpu_inner(request)

        if current.owner == request.requester:
            # Already own it
            return GPUAcquireResponse(
                success=True,
                lease_id=current.lease_id,
                message="Already own GPU",
            )

        await asyncio.sleep(poll_interval)
        elapsed += poll_interval

    # Timeout
    return GPUAcquireResponse(
        success=False,
        message=f"Timeout waiting for GPU after {timeout}s",
        queue_position=await _state_manager.add_to_gpu_queue(request.requester.value),
    )


# =============================================================================
# Container Lifecycle Endpoints
# =============================================================================

@app.get("/containers/status")
async def get_container_status() -> ContainerStatus:
    """Get status of all containers."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    # If docker manager available, refresh from Docker
    if _docker_manager:
        try:
            status = await _docker_manager.get_status()
            await _state_manager.update_container_status(status)
            return status
        except Exception as e:
            logger.warning(f"Could not refresh container status: {e}")

    return await _state_manager.get_container_status()


@app.post("/containers/live/stop")
async def stop_live_stack():
    """Stop the live stack and release GPU."""
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    try:
        result = await _docker_manager.stop_live()
        await _state_manager.release_gpu()
        return {"success": True, "message": "Live stack stopped", "details": result}
    except Exception as e:
        logger.exception(f"Error stopping live stack: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/containers/live/start")
async def start_live_stack(request: ContainerStartRequest):
    """Start the live stack."""
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    try:
        result = await _docker_manager.start_live(gpu_enabled=request.gpu_enabled)
        if request.gpu_enabled:
            import uuid
            await _state_manager.set_gpu_owner(
                GPUOwner.CORE,
                str(uuid.uuid4()),
                "live_stack_start"
            )
        return {"success": True, "message": "Live stack started", "details": result}
    except Exception as e:
        logger.exception(f"Error starting live stack: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/containers/candidate/stop")
async def stop_candidate_stack():
    """Stop the candidate stack."""
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    try:
        result = await _docker_manager.stop_candidate()
        # Release GPU if candidate owned it
        current = await _state_manager.get_gpu_status()
        if current.owner in (GPUOwner.CORE_CANDIDATE, GPUOwner.STUDY_CANDIDATE):
            await _state_manager.release_gpu()
        return {"success": True, "message": "Candidate stack stopped", "details": result}
    except Exception as e:
        logger.exception(f"Error stopping candidate stack: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/containers/candidate/start")
async def start_candidate_stack(request: ContainerStartRequest):
    """Start the candidate stack."""
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    try:
        result = await _docker_manager.start_candidate(gpu_enabled=request.gpu_enabled)
        if request.gpu_enabled:
            import uuid
            await _state_manager.set_gpu_owner(
                GPUOwner.CORE_CANDIDATE,
                str(uuid.uuid4()),
                "candidate_stack_start"
            )
        return {"success": True, "message": "Candidate stack started", "details": result}
    except Exception as e:
        logger.exception(f"Error starting candidate stack: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/containers/swap")
async def swap_service(request: ContainerSwapRequest):
    """Swap a service between live and candidate."""
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    try:
        result = await _docker_manager.swap_service(request.service, request.target)
        return {"success": True, "message": f"Swapped {request.service} to {request.target}", "details": result}
    except Exception as e:
        logger.exception(f"Error swapping service: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Handoff Protocol Endpoints
# =============================================================================

@app.post("/handoff/prime-to-study")
async def handoff_prime_to_study(request: HandoffRequest = None):
    """Initiate GPU handoff to Study — transition to MEDITATION via lifecycle."""
    if _lifecycle_machine is not None:
        from gaia_common.lifecycle.states import TransitionTrigger, LifecycleState
        result = await _lifecycle_machine.transition(
            TransitionTrigger.TRAINING_SCHEDULED,
            reason="handoff_prime_to_study")
        return {"ok": result.ok, "state": result.to_state,
                "elapsed_s": result.elapsed_s, "error": result.error}

    # Legacy fallback
    if _handoff_manager is None:
        raise HTTPException(status_code=501, detail="Handoff manager not available")
    if request is None:
        request = HandoffRequest(handoff_type=HandoffType.PRIME_TO_STUDY)
    try:
        handoff = await _handoff_manager.start_prime_to_study(request)
        return handoff
    except Exception as e:
        logger.exception(f"Error starting prime-to-study handoff: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/handoff/study-to-prime")
async def handoff_study_to_prime(request: HandoffRequest = None):
    """Return GPU from Study — transition from MEDITATION to AWAKE via lifecycle."""
    if _lifecycle_machine is not None:
        from gaia_common.lifecycle.states import TransitionTrigger
        result = await _lifecycle_machine.transition(
            TransitionTrigger.TRAINING_COMPLETE,
            reason="handoff_study_to_prime")
        return {"ok": result.ok, "state": result.to_state,
                "elapsed_s": result.elapsed_s, "error": result.error}

    # Legacy fallback
    if _handoff_manager is None:
        raise HTTPException(status_code=501, detail="Handoff manager not available")
    if request is None:
        request = HandoffRequest(handoff_type=HandoffType.STUDY_TO_PRIME)
    try:
        handoff = await _handoff_manager.start_study_to_prime(request)
        return handoff
    except Exception as e:
        logger.exception(f"Error starting study-to-prime handoff: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/handoff/{handoff_id}/status")
async def get_handoff_status(handoff_id: str) -> HandoffStatus:
    """Get status of a handoff operation."""
    if _state_manager is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    handoff = await _state_manager.get_handoff_by_id(handoff_id)
    if handoff is None:
        raise HTTPException(status_code=404, detail=f"Handoff {handoff_id} not found")

    return handoff


# =============================================================================
# Sleep Cycle GPU Management
# =============================================================================

@app.post("/gpu/sleep")
async def gpu_sleep():
    """Release GPU for sleep — transition to SLEEP via lifecycle machine.

    Called by gaia-core's SleepCycleLoop when entering SLEEPING state.
    Delegates to lifecycle machine which handles tier unloading.
    """
    if _lifecycle_machine is not None:
        from gaia_common.lifecycle.states import TransitionTrigger, LifecycleState
        # Guard: MEDITATION means Study owns GPU for training — do NOT sleep
        current = LifecycleState(_lifecycle_machine._snapshot.state)
        if current == LifecycleState.MEDITATION:
            logger.info("GPU sleep rejected — MEDITATION active (study owns GPU)")
            return {"ok": True, "message": "MEDITATION active — study owns GPU", "state": current.value}
        # reason="standby_idle" (not "sleep_cycle") so the model doesn't
        # see "sleep_cycle" in event-buffer recent_events and frame its
        # state as biographical sleep.
        result = await _lifecycle_machine.transition(
            TransitionTrigger.IDLE_TIMEOUT, reason="standby_idle")
        if result.ok:
            return {"ok": True, "message": "GPU released for sleep via lifecycle", "state": result.to_state}
        # If lifecycle says invalid transition (e.g. already sleeping), that's ok
        return {"ok": True, "message": f"Lifecycle: {result.error}", "state": result.from_state}

    # Fallback to legacy GPU manager
    if _gpu_manager is None:
        raise HTTPException(status_code=501, detail="GPU manager not available")
    try:
        success = await _gpu_manager.request_release_from_core()
        if not success:
            raise HTTPException(status_code=500, detail="Failed to release GPU for sleep")
        if _state_manager:
            await _state_manager.release_gpu()
        logger.info("GPU released for sleep cycle (legacy)")
        return {"ok": True, "message": "GPU released for sleep"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error releasing GPU for sleep: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/gpu/wake")
async def gpu_wake():
    """Reclaim GPU after wake — transition to AWAKE via lifecycle machine.

    Called by gaia-core's SleepCycleLoop when entering WAKING state.
    Delegates to lifecycle machine which handles tier loading + KV prewarm.
    """
    from gaia_common.utils.maintenance import is_maintenance_active
    if is_maintenance_active():
        logger.info("GPU wake suppressed — maintenance mode active")
        return {"ok": False, "message": "maintenance mode active", "state": "suppressed"}

    if _lifecycle_machine is not None:
        from gaia_common.lifecycle.states import LifecycleState, TransitionTrigger
        # 6fez: training holds the GPU until it is released; a wake never
        # pre-empts it (the lifecycle table no longer allows it either).
        _state = getattr(getattr(_lifecycle_machine, "_snapshot", None), "state", None)
        if getattr(_state, "value", _state) == LifecycleState.MEDITATION.value:
            logger.info("GPU wake suppressed — training (meditation) holds the GPU")
            return {"ok": False, "message": "training holds the GPU", "state": "meditation"}
        # a0un: an explicit shift (e.g. POST /consciousness/awake) syncs the FSM
        # only when it finishes, so mid-shift the FSM still reads asleep and a
        # wake would apply the resting gear over it. The shift already wakes her.
        _in_flight = getattr(_consciousness_matrix, "explicit_config_in_flight", None)
        if _in_flight:
            logger.info("GPU wake dropped — explicit shift to '%s' in flight", _in_flight)
            return {"ok": True, "message": f"explicit shift to {_in_flight} in flight", "state": _in_flight}
        result = await _lifecycle_machine.transition(
            TransitionTrigger.WAKE_SIGNAL, reason="gpu_wake")
        if result.ok:
            return {"ok": True, "message": "GPU reclaimed via lifecycle", "state": result.to_state}
        return {"ok": False, "message": f"Lifecycle: {result.error}", "state": result.from_state}

    # Fallback to legacy GPU manager
    if _gpu_manager is None:
        raise HTTPException(status_code=501, detail="GPU manager not available")
    try:
        success = await _gpu_manager.request_reclaim_by_core()
        if not success:
            raise HTTPException(status_code=500, detail="Failed to reclaim GPU on wake")
        if _state_manager:
            import uuid
            await _state_manager.set_gpu_owner(
                GPUOwner.CORE, str(uuid.uuid4()), "sleep_wake_reclaim"
            )
        logger.info("GPU reclaimed after wake cycle (legacy)")
        return {"ok": True, "message": "GPU reclaimed after wake"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error reclaiming GPU on wake: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Single Container Restart (used by self-awareness training pipeline)
# =============================================================================

_RESTART_ALLOWED = {
    "gaia-prime", "gaia-core", "gaia-web",
    "gaia-study", "gaia-mcp", "gaia-audio",
}


@app.post("/containers/{container_name}/restart")
async def restart_single_container(container_name: str):
    """Restart a single container by name.

    Used by the self-awareness pipeline to restart gaia-prime after
    deploying new model weights. Whitelist prevents arbitrary restarts.
    """
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    if container_name not in _RESTART_ALLOWED:
        raise HTTPException(
            status_code=403,
            detail=f"Container '{container_name}' not in restart whitelist",
        )

    try:
        ok = await _docker_manager.restart_container(container_name)
        if ok:
            logger.info("Restarted container %s", container_name)
            return {"ok": True, "container": container_name}
        else:
            raise HTTPException(status_code=500, detail=f"Restart of {container_name} returned False")
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error restarting container %s", container_name)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Warm Pool Sync (copy merged model to warm pool for vLLM)
# =============================================================================

class WarmPoolSyncRequest(BaseModel):
    model: str  # e.g. "Qwen3.5-4B-Abliterated-merged"


@app.post("/warm-pool/sync")
async def warm_pool_sync(request: WarmPoolSyncRequest):
    """Copy a model from gaia-models/ to /warm_pool/.

    Used after merge+requantize to make the new merged model available
    to gaia-prime (which mounts /mnt/gaia_warm_pool as /models).
    """
    import shutil

    models_dir = Path(os.environ.get("MODELS_DIR", "/models"))
    warm_pool = Path(os.environ.get("WARM_POOL_DIR", "/warm_pool"))
    src = models_dir / request.model
    dst = warm_pool / request.model

    if not src.exists():
        raise HTTPException(status_code=404, detail=f"Source model not found: {src}")

    if not warm_pool.exists():
        raise HTTPException(
            status_code=501,
            detail=f"Warm pool not mounted at {warm_pool} — check the orchestrator's warm-pool volume",
        )

    try:
        logger.info("Syncing model %s → %s", src, dst)
        shutil.copytree(str(src), str(dst), dirs_exist_ok=True)
        # Calculate synced size
        total_bytes = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
        size_gb = total_bytes / (1024 ** 3)
        logger.info("Warm pool sync complete: %s (%.2f GB)", request.model, size_gb)
        return {"ok": True, "model": request.model, "size_gb": round(size_gb, 2)}
    except Exception as e:
        logger.exception("Warm pool sync failed for %s", request.model)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Candidate Rollback Endpoints
# =============================================================================

# Maps logical service names to container names (must match docker-compose.candidate.yml)
_CANDIDATE_CONTAINERS: dict[str, str] = {
    "core":         "gaia-core-candidate",
    "web":          "gaia-web-candidate",
    "mcp":          "gaia-mcp-candidate",
    "study":        "gaia-study-candidate",
    "orchestrator": "gaia-orchestrator-candidate",
    "audio":        "gaia-audio-candidate",
    "prime":        "gaia-prime-candidate",
}

_REPO_ROOT = Path("/gaia/GAIA_Project")
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


class RollbackRequest(BaseModel):
    sha: str
    services: List[str]

    @field_validator("sha")
    @classmethod
    def _validate_sha(cls, v: str) -> str:
        if not _SHA_RE.match(v):
            raise ValueError(f"Invalid git SHA: {v!r}")
        return v

    @field_validator("services")
    @classmethod
    def _validate_services(cls, v: List[str]) -> List[str]:
        unknown = set(v) - set(_CANDIDATE_CONTAINERS)
        if unknown:
            raise ValueError(f"Unknown services: {unknown}")
        return v


@app.get("/candidate/snapshot")
async def candidate_snapshot():
    """Return the current git HEAD SHA — the stable-state reference for the resilience pipeline."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise HTTPException(status_code=500, detail=f"git rev-parse failed: {result.stderr.strip()}")
        sha = result.stdout.strip()
        return {
            "sha": sha,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="git rev-parse timed out")
    except Exception as e:
        logger.exception("candidate_snapshot failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/candidate/rollback")
async def candidate_rollback(request: RollbackRequest):
    """
    Restore all candidates/ files to the given git SHA and restart affected containers.

    Called by CandidateCheckpointManager.restore() when an LLM-generated fix fails
    health checks. This is the guaranteed fallback safety net for the autonomous
    resilience pipeline.
    """
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    sha = request.sha
    if not _is_ancestor_of_head(sha):
        raise HTTPException(status_code=422, detail="sha is not an ancestor of HEAD")
    logger.warning(
        "ROLLBACK requested: sha=%s services=%s", sha[:8], request.services
    )

    # 1. Restore files via git
    try:
        result = _run_git(["checkout", sha, "--", "candidates/"])
        if result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"git checkout failed: {result.stderr.strip()}",
            )
        logger.info("git checkout %s -- candidates/ complete", sha[:8])
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="git checkout timed out")

    # 2. Restart affected containers (skip self — orchestrator restarts last)
    restart_self = "orchestrator" in request.services
    containers_to_restart = [
        _CANDIDATE_CONTAINERS[svc]
        for svc in request.services
        if svc != "orchestrator" and svc in _CANDIDATE_CONTAINERS
    ]

    restart_errors: list[str] = []
    for container_name in containers_to_restart:
        try:
            ok = await _docker_manager.restart_container(container_name)
            if ok:
                logger.info("Restarted %s", container_name)
            else:
                restart_errors.append(f"{container_name}: restart returned False")
        except Exception as exc:
            restart_errors.append(f"{container_name}: {exc}")
            logger.warning("Error restarting %s: %s", container_name, exc)

    response = {
        "ok": True,
        "sha": sha,
        "services_restored": request.services,
        "containers_restarted": containers_to_restart,
        "errors": restart_errors,
    }

    # Restart self last (response will be sent before the restart kills this container)
    if restart_self:
        logger.warning("Scheduling self-restart (gaia-orchestrator-candidate)...")
        asyncio.get_event_loop().call_later(
            1.0,
            lambda: subprocess.Popen(
                ["docker", "restart", "gaia-orchestrator-candidate"]
            ),
        )

    return response


# =============================================================================
# Self-Deploy: production rollback + auto-commit (kmcb)
# Design: knowledge/blueprints/GAIA_SELF_RESTART.md — the orchestrator is the
# "hands" (git + docker); gaia-doctor is the deadman supervisor that calls
# these endpoints. Requires the repo mounted rw (docker-compose.yml).
# =============================================================================

_PROD_CONTAINERS: dict[str, str] = {
    "core": "gaia-core",
    "web": "gaia-web",
    "mcp": "gaia-mcp",
    "study": "gaia-study",
    "orchestrator": "gaia-orchestrator",
    "audio": "gaia-audio",
}

# Logical service -> git pathspecs (prod tree). "common" is a library:
# it has source to restore but no container of its own.
_PROD_SRC_DIRS: dict[str, list] = {
    "core": ["gaia-core"],
    "web": ["gaia-web"],
    "mcp": ["gaia-mcp"],
    "study": ["gaia-study"],
    "orchestrator": ["gaia-orchestrator"],
    "audio": ["gaia-audio"],
    "common": ["gaia-common"],
}


class DeployRollbackRequest(BaseModel):
    sha: str
    services: List[str]
    scope: str = "production"   # production | candidates | both

    @field_validator("sha")
    @classmethod
    def _validate_sha(cls, v: str) -> str:
        if not _SHA_RE.match(v):
            raise ValueError(f"Invalid git SHA: {v!r}")
        return v

    @field_validator("services")
    @classmethod
    def _validate_services(cls, v: List[str]) -> List[str]:
        unknown = set(v) - set(_PROD_SRC_DIRS)
        if unknown:
            raise ValueError(f"Unknown services: {unknown}")
        return v

    @field_validator("scope")
    @classmethod
    def _validate_scope(cls, v: str) -> str:
        if v not in ("production", "candidates", "both"):
            raise ValueError(f"Unknown scope: {v!r}")
        return v


class DeployCommitRequest(BaseModel):
    services: List[str]
    message: str

    @field_validator("services")
    @classmethod
    def _validate_services(cls, v: List[str]) -> List[str]:
        unknown = set(v) - set(_PROD_SRC_DIRS)
        if unknown:
            raise ValueError(f"Unknown services: {unknown}")
        return v


def _run_git(args: list, timeout: int = 30) -> subprocess.CompletedProcess:
    # Hooks and fsmonitor never run from the orchestrator's git calls.
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", *args],
        cwd=_REPO_ROOT, capture_output=True, text=True, timeout=timeout,
    )


def _is_ancestor_of_head(sha: str) -> bool:
    """A rollback goes back along this branch's own history, never sideways."""
    try:
        return _run_git(["merge-base", "--is-ancestor", sha, "HEAD"], timeout=15).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


# The last self-deploy commit that passed its deadman (kmcb). Kept on a
# volume only the orchestrator mounts; the doctor reads it via /deploy/lkg.
_DEPLOY_STATE_DIR = Path(os.environ.get("ORCHESTRATOR_DEPLOY_STATE_DIR", "/deploy_state"))


def _lkg_path() -> Path:
    return _DEPLOY_STATE_DIR / "lkg.json"


def _write_lkg(sha: str, message: str) -> None:
    try:
        _DEPLOY_STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _lkg_path().with_suffix(".tmp")
        tmp.write_text(json.dumps({"sha": sha, "summary": message.splitlines()[0][:200] if message else "",
                                   "time": datetime.now(timezone.utc).isoformat()}, indent=2))
        tmp.replace(_lkg_path())
    except OSError:
        logger.warning("Could not record the last known good commit", exc_info=True)


def _read_lkg() -> Optional[str]:
    try:
        sha = json.loads(_lkg_path().read_text()).get("sha")
    except (OSError, ValueError, AttributeError):
        return None
    return sha if isinstance(sha, str) and _SHA_RE.match(sha) else None


@app.get("/deploy/lkg")
async def deploy_lkg():
    """The last self-deploy commit that passed its deadman, or null."""
    sha = _read_lkg()
    if sha and not _is_ancestor_of_head(sha):
        sha = None
    return {"sha": sha}


@app.post("/deploy/rollback")
async def deploy_rollback(request: DeployRollbackRequest):
    """Restore service source dirs to a git SHA and restart their containers.

    The production-tree generalization of /candidate/rollback. Called by
    gaia-doctor when a self-deploy fails its deadman check.
    """
    if _docker_manager is None:
        raise HTTPException(status_code=501, detail="Docker manager not available")

    pathspecs: list = []
    for svc in request.services:
        if request.scope in ("production", "both"):
            pathspecs.extend(_PROD_SRC_DIRS[svc])
        if request.scope in ("candidates", "both"):
            pathspecs.extend(f"candidates/{d}" for d in _PROD_SRC_DIRS[svc])

    if not _is_ancestor_of_head(request.sha):
        raise HTTPException(status_code=422, detail="sha is not an ancestor of HEAD")
    logger.warning("DEPLOY ROLLBACK: sha=%s scope=%s services=%s",
                   request.sha[:8], request.scope, request.services)
    try:
        result = _run_git(["checkout", request.sha, "--", *pathspecs])
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="git checkout timed out")
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=f"git checkout failed: {result.stderr.strip()}")

    restart_self = "orchestrator" in request.services
    containers = []
    if request.scope in ("production", "both"):
        containers.extend(_PROD_CONTAINERS[s] for s in request.services
                          if s != "orchestrator" and s in _PROD_CONTAINERS)
    if request.scope in ("candidates", "both"):
        containers.extend(_CANDIDATE_CONTAINERS[s] for s in request.services
                          if s != "orchestrator" and s in _CANDIDATE_CONTAINERS)

    errors: list = []
    for name in containers:
        try:
            if not await _docker_manager.restart_container(name):
                errors.append(f"{name}: restart returned False")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if restart_self:
        logger.warning("Scheduling self-restart (gaia-orchestrator)...")
        asyncio.get_event_loop().call_later(
            1.0, lambda: subprocess.Popen(["docker", "restart", "gaia-orchestrator"]))

    return {"ok": not errors, "sha": request.sha, "scope": request.scope,
            "containers_restarted": containers, "errors": errors}


@app.post("/deploy/commit")
async def deploy_commit(request: DeployCommitRequest):
    """Auto-commit a verified self-deploy (kmcb decision 2026-07-16).

    Called by gaia-doctor after the deadman passes. Each successful
    self-deploy becomes a rollback anchor and an audit-trail commit.
    Commits locally only — GAIA never pushes.
    """
    pathspecs = [d for svc in request.services for d in _PROD_SRC_DIRS[svc]]
    pathspecs += [f"candidates/{d}" for svc in request.services for d in _PROD_SRC_DIRS[svc]]

    try:
        add = _run_git(["add", "--", *pathspecs])
        if add.returncode != 0:
            raise HTTPException(status_code=500, detail=f"git add failed: {add.stderr.strip()}")
        staged = _run_git(["diff", "--cached", "--quiet"])
        if staged.returncode == 0:
            raise HTTPException(status_code=409, detail="nothing staged — no changes to commit")
        commit = _run_git([
            "-c", "user.name=GAIA Self-Deploy",
            "-c", "user.email=gaia@localhost",
            "commit", "-m", request.message,
        ])
        if commit.returncode != 0:
            raise HTTPException(status_code=500, detail=f"git commit failed: {commit.stderr.strip()}")
        sha = _run_git(["rev-parse", "HEAD"]).stdout.strip()
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="git operation timed out")

    logger.warning("SELF-DEPLOY COMMIT: %s (%s)", sha[:8], request.message.splitlines()[0][:80])
    if _SHA_RE.match(sha or ""):
        _write_lkg(sha, request.message)
    return {"ok": True, "sha": sha}


class DeployPromoteRequest(BaseModel):
    files: List[str]
    # The manifest's services: every file must belong to one of them.
    services: List[str]

    @field_validator("services")
    @classmethod
    def _validate_services(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("services must be non-empty")
        unknown = set(v) - set(_PROD_SRC_DIRS)
        if unknown:
            raise ValueError(f"Unknown services: {unknown}")
        if set(v) == {"common"}:
            raise ValueError("common is a library: it deploys with a service that loads it")
        return v

    @model_validator(mode="after")
    def _files_belong_to_services(self):
        listed = {f"candidates/{d}/" for svc in self.services for d in _PROD_SRC_DIRS[svc]}
        stray = [p for p in self.files if not p.startswith(tuple(listed))]
        if stray:
            raise ValueError(f"files outside the listed services {self.services}: {stray}")
        return self

    @field_validator("files")
    @classmethod
    def _validate_files(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("files must be non-empty")
        allowed_prefixes = tuple(
            f"candidates/{d}/" for dirs in _PROD_SRC_DIRS.values() for d in dirs
        )
        for p in v:
            if ".." in p or p.startswith("/"):
                raise ValueError(f"Illegal path: {p!r}")
            if not p.startswith(allowed_prefixes):
                raise ValueError(f"Path outside promotable service dirs: {p!r}")
        return v


def _has_symlink_between(root: Path, path: Path) -> bool:
    """Any link at `path` or a directory between `root` and it."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _promote_path_problem(src: Path, dst: Path) -> Optional[str]:
    """Why a candidate file can't be copied to production, or None.

    Both ends are plain files inside their own tree: no links on the way,
    the candidate resolves under candidates/, the destination under the
    repo outside candidates/."""
    cand_root = _REPO_ROOT / "candidates"
    if _has_symlink_between(_REPO_ROOT, src):
        return "candidate path is or passes through a symlink"
    if not src.is_file():
        return "candidate file does not exist"
    try:
        src.resolve(strict=True).relative_to(cand_root.resolve())
    except (OSError, ValueError):
        return "candidate file resolves outside candidates/"
    if _has_symlink_between(_REPO_ROOT, dst):
        return "production path is or passes through a symlink"
    try:
        real_dst = dst.resolve()
        real_dst.relative_to(_REPO_ROOT.resolve())
    except (OSError, ValueError):
        return "production path resolves outside the repo"
    try:
        real_dst.relative_to(cand_root.resolve())
        return "production path resolves inside candidates/"
    except ValueError:
        pass
    return None


@app.post("/deploy/promote")
async def deploy_promote(request: DeployPromoteRequest):
    """Promote validated candidate files into the production tree (nfi3).

    Called by gaia-doctor before restarting a self-deploy's containers,
    for manifests carrying promote_files (CodeMind fixes land in
    candidates/ first; this is the candidate->prod copy step). Rollback
    (scope=both) restores both trees if the deploy fails its deadman.
    """
    import shutil

    promoted: list = []
    errors: list = []
    for rel in request.files:
        src = _REPO_ROOT / rel
        dst = _REPO_ROOT / rel[len("candidates/"):]
        why = _promote_path_problem(src, dst)
        if why:
            logger.warning("SELF-DEPLOY PROMOTE refused %s: %s", rel, why)
            errors.append(f"{rel}: {why}")
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst, follow_symlinks=False)
            promoted.append(str(dst.relative_to(_REPO_ROOT)))
        except OSError as exc:
            errors.append(f"{rel}: {exc}")

    if errors and not promoted:
        raise HTTPException(status_code=500, detail={"errors": errors})
    logger.warning("SELF-DEPLOY PROMOTE: %d file(s) candidates->prod%s",
                   len(promoted), f" ({len(errors)} errors)" if errors else "")
    return {"ok": not errors, "promoted": promoted, "errors": errors}


# a0aw.2: CodeMind's TEST step. The tests run in a throwaway container from
# the core candidate image: no network, no secrets, code and knowledge
# read-only, /models read-only (when its host path is given), and scratch
# /shared and /tmp that vanish with the container.
_CANDIDATE_TEST_TARGETS = {
    # service -> (working dir, top-level dirs a test path may start with)
    "gaia-core": ("/app", ("tests/", "gaia_core/")),
    "gaia-common": ("/gaia-common", ("tests/", "gaia_common/")),
}
_CANDIDATE_TEST_IMAGE = os.environ.get("CANDIDATE_TEST_IMAGE", "localhost:5000/gaia-core-candidate:cuda")
# Bind sources are host paths: the repo is mounted at the same path inside.
_CANDIDATE_TEST_HOST_REPO = os.environ.get("CANDIDATE_TEST_HOST_REPO", str(_REPO_ROOT))
_CANDIDATE_TEST_MODELS_HOST = os.environ.get("CANDIDATE_TEST_MODELS_HOST", "")
_CANDIDATE_TEST_USER = os.environ.get("CANDIDATE_TEST_USER", "1000:1000")


def candidate_test_command(workdir: str, paths: list, name: str,
                           trace_file: str = "", trace_exclude: str = "") -> list:
    """The `docker run` that runs candidate tests in a throwaway container.
    With trace_file (z4k8), the lines of that file run by every test but
    trace_exclude are reported at the end of the output."""
    repo = _CANDIDATE_TEST_HOST_REPO.rstrip("/")
    cmd = ["docker", "run", "--rm", "--name", name,
           "--network", "none", "--user", _CANDIDATE_TEST_USER,
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--pids-limit", "512",
           "--tmpfs", "/tmp", "--tmpfs", "/shared",
           "-v", f"{repo}/candidates/gaia-core:/app:ro",
           "-v", f"{repo}/candidates/gaia-common:/gaia-common:ro",
           "-v", f"{repo}/knowledge:/knowledge:ro",
           "-v", f"{repo}/gaia-engine/gaia_engine:/usr/local/lib/python3.11/site-packages/gaia_engine:ro"]
    if _CANDIDATE_TEST_MODELS_HOST:
        cmd += ["-v", f"{_CANDIDATE_TEST_MODELS_HOST}:/models:ro"]
    cmd += ["-e", "PYTHONPATH=/app:/gaia-common", "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "SHARED_DIR=/shared", "-e", "HOME=/tmp",
            "-e", "GAIA_PERSONAS_DIR=/knowledge/personas",
            "-e", "GAIA_DEPLOY_REQUESTS_DIR=/tmp/deploy_requests"]
    trace = []
    if trace_file:
        cmd += ["-e", f"GAIA_TRACE_FILE={trace_file}", "-e", f"GAIA_TRACE_EXCLUDE={trace_exclude}"]
        trace = ["-p", "gaia_common.utils.codemind_trace"]
    cmd += ["-w", workdir, "--entrypoint", "python", _CANDIDATE_TEST_IMAGE,
            "-m", "pytest", "-q", "-p", "no:cacheprovider", *trace, "--tb=short", "--no-header", *paths]
    return cmd


class CandidateTestRequest(BaseModel):
    service: str
    paths: list[str]
    timeout: int = 300
    trace_file: str = ""      # z4k8: a path suffix, e.g. gaia_core/models/x.py
    trace_exclude: str = ""   # a test path whose runs don't count (her own)

    @field_validator("trace_file", "trace_exclude")
    @classmethod
    def _trace_path(cls, v: str) -> str:
        if v and (not re.match(r"^(?:gaia_core|gaia_common|tests)/[\w/]+\.py$", v) or ".." in v):
            raise ValueError("trace paths are a module or test path under the service")
        return v

    @field_validator("service")
    @classmethod
    def _known_service(cls, v: str) -> str:
        if v not in _CANDIDATE_TEST_TARGETS:
            raise ValueError(f"no candidate test target for {v!r}")
        return v

    @field_validator("paths")
    @classmethod
    def _test_files_only(cls, v: list[str]) -> list[str]:
        if not v or len(v) > 40:
            raise ValueError("between 1 and 40 test paths")
        for p in v:
            name = p.rsplit("/", 1)[-1]
            if (p.startswith(("/", "-")) or ".." in p.split("/") or not p.endswith(".py")
                    or not name.startswith("test_") or any(c in p for c in " ;&|$`\\'\"")):
                raise ValueError(f"not a test file path: {p!r}")
        return v


_PYTEST_SUMMARY_RE = re.compile(r"^=*\s*(?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed)"
                                r"(?:, )?)+.*\bin [\d.]+s|^=*\s*no tests ran\b|^ERROR\b|^Interrupted:")


def pytest_summary(text: str) -> str:
    """pytest's own summary line ("1 failed, 53 passed in 5.85s"), not any line
    that happens to say "error"."""
    for ln in reversed([x.strip() for x in (text or "").splitlines() if x.strip()]):
        if _PYTEST_SUMMARY_RE.search(ln):
            return ln.strip("= ")
    return ""


@app.post("/candidate/test")
async def candidate_test(request: CandidateTestRequest):
    """Run the given test files in a throwaway candidate container (a0aw.2).
    Returns {ok, returncode, summary, output} where output is the tail of
    pytest's report."""
    workdir, prefixes = _CANDIDATE_TEST_TARGETS[request.service]
    bad = [p for p in request.paths if not p.startswith(prefixes)]
    if bad:
        raise HTTPException(status_code=422, detail=f"paths outside {prefixes}: {bad}")
    import uuid
    name = f"gaia-candidate-test-{uuid.uuid4().hex[:10]}"
    cmd = candidate_test_command(workdir, request.paths, name, request.trace_file, request.trace_exclude)
    timeout = max(30, min(int(request.timeout), 900))
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(None, lambda: subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False))
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)
        return {"ok": False, "returncode": None, "summary": f"timed out after {timeout}s", "output": ""}
    # pytest's report last: logging noise on stderr at interpreter exit
    # ("--- Logging error ---") came after it and was taken for the summary,
    # so five of her CodeMind attempts were logged with no reason (c2kz trial).
    output = (result.stderr or "") + (result.stdout or "")
    summary = pytest_summary(result.stdout or "") or pytest_summary(output) or f"pytest exited {result.returncode}"
    logger.info("Candidate tests (%s, %d file(s)): rc=%s %s",
                request.service, len(request.paths), result.returncode, summary)
    return {"ok": result.returncode == 0, "returncode": result.returncode,
            "summary": summary, "output": output[-4000:]}


# =============================================================================
# Training Subprocess Monitoring
# =============================================================================

@app.get("/training/status")
async def get_training_status():
    """Get training subprocess status from gaia-study."""
    if _gpu_manager is None:
        raise HTTPException(status_code=501, detail="GPU manager not available")

    return await _gpu_manager.get_training_status()


@app.post("/training/validate")
async def validate_training():
    """Validate a completed training run (adapter files, loss, state)."""
    if _gpu_manager is None:
        raise HTTPException(status_code=501, detail="GPU manager not available")

    return await _gpu_manager.validate_training_result()


@app.post("/training/kill")
async def kill_training():
    """Force-kill the training subprocess (last resort)."""
    if _gpu_manager is None:
        raise HTTPException(status_code=501, detail="GPU manager not available")

    return await _gpu_manager.kill_training_subprocess()


# =============================================================================
# Notification Endpoints
# =============================================================================

@app.post("/notify/oracle-fallback")
async def notify_oracle_fallback(notification: OracleNotification):
    """Receive notification that Oracle fallback is being used."""
    logger.warning(
        f"Oracle fallback: {notification.fallback_model} used for {notification.original_role}"
    )

    if _notification_manager:
        await _notification_manager.broadcast(
            Notification(
                notification_type=NotificationType.ORACLE_FALLBACK,
                title="Cloud Inference Active",
                message=f"Using {notification.fallback_model} for {notification.original_role}",
                data=notification.model_dump(),
            )
        )

    return {"success": True, "message": "Notification received"}


@app.websocket("/ws/notifications")
async def websocket_notifications(websocket: WebSocket):
    """WebSocket endpoint for real-time notifications."""
    await websocket.accept()

    if _notification_manager:
        await _notification_manager.connect(websocket)
        try:
            while True:
                # Keep connection alive, handle any client messages
                await websocket.receive_text()
                # Echo or handle as needed
        except WebSocketDisconnect:
            await _notification_manager.disconnect(websocket)
    else:
        await websocket.close(code=1011, reason="Notification manager not available")


# =============================================================================
# GPU Watch Rotation
# =============================================================================

@app.get("/watch/state")
async def get_watch_state():
    """Get current GPU watch rotation state."""
    if _watch_manager is None:
        raise HTTPException(status_code=501, detail="Watch manager not available")
    return await _watch_manager.get_state()


@app.post("/watch/focus")
async def watch_focus(reason: str = "user_request", priority: str = "NORMAL"):
    """Transition to FOCUSING via the lifecycle machine.

    Priority: URGENT (immediate yield), NORMAL (finish current batch),
    SCHEDULED (pre-emptive coordination).
    """
    if _lifecycle_machine is not None:
        from gaia_common.lifecycle.states import TransitionTrigger, LifecycleState
        result = await _lifecycle_machine.transition(
            TransitionTrigger.USER_REQUEST, target=LifecycleState.FOCUSING,
            reason=f"watch_focus: {reason}")
        return {"ok": result.ok, "state": result.to_state,
                "elapsed_s": result.elapsed_s, "error": result.error}

    raise HTTPException(status_code=501, detail="Lifecycle machine not available")


@app.post("/watch/idle")
async def watch_idle(reason: str = "inactivity"):
    """Transition to AWAKE via the lifecycle machine."""
    if _lifecycle_machine is not None:
        from gaia_common.lifecycle.states import TransitionTrigger, LifecycleState
        result = await _lifecycle_machine.transition(
            TransitionTrigger.USER_REQUEST, target=LifecycleState.AWAKE,
            reason=f"watch_idle: {reason}")
        return {"ok": result.ok, "state": result.to_state,
                "elapsed_s": result.elapsed_s, "error": result.error}

    raise HTTPException(status_code=501, detail="Lifecycle machine not available")


# =============================================================================
# Tier Router — Automatic GPU Handoff
# =============================================================================

class TierInferRequest(BaseModel):
    """Request to infer on a specific tier with automatic GPU handoff."""
    tier: str
    messages: list
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    device: str = "cuda"


class TierEnsureRequest(BaseModel):
    """Request to ensure a tier's model is loaded."""
    tier: str
    device: str = "cuda"


@app.post("/tier/infer")
async def tier_infer(req: TierInferRequest):
    """Infer on a specific tier with automatic GPU handoff.

    Just specify which tier you want to talk to — the router handles
    loading/unloading models transparently.
    """
    if _tier_router is None:
        raise HTTPException(status_code=501, detail="Tier router not available")
    result = await _tier_router.infer(
        tier=req.tier, messages=req.messages, max_tokens=req.max_tokens,
        temperature=req.temperature, top_p=req.top_p, device=req.device)
    if "error" in result and "_handoff" not in result:
        raise HTTPException(status_code=500, detail=result["error"])
    return result


@app.post("/tier/ensure")
async def tier_ensure(req: TierEnsureRequest):
    """Ensure a tier's model is loaded on GPU.

    If another tier is loaded, it will be unloaded first.
    """
    if _tier_router is None:
        raise HTTPException(status_code=501, detail="Tier router not available")
    result = await _tier_router.ensure_tier(tier=req.tier, device=req.device)
    if not result.get("ok"):
        raise HTTPException(status_code=500, detail=result.get("error", "ensure failed"))
    return result


@app.get("/tier/status")
async def tier_status():
    """Check which tiers currently have models loaded."""
    if _tier_router is None:
        raise HTTPException(status_code=501, detail="Tier router not available")
    return await _tier_router.get_loaded_tiers()


@app.post("/tier/unload-all")
async def tier_unload_all():
    """Unload all tiers — zero GPU memory."""
    if _tier_router is None:
        raise HTTPException(status_code=501, detail="Tier router not available")
    return await _tier_router.unload_all()


@app.post("/tier/sae-record")
async def tier_sae_record(tier: str, tag: str = "handoff_test"):
    """Trigger SAE atlas recording on a loaded tier."""
    if _tier_router is None:
        raise HTTPException(status_code=501, detail="Tier router not available")
    return await _tier_router.sae_record(tier=tier, tag=tag)


# =============================================================================
# Lifecycle State Machine — Unified GPU Lifecycle
# =============================================================================

class LifecycleTransitionRequest(BaseModel):
    """Request a lifecycle state transition."""
    trigger: str
    target: Optional[str] = None
    reason: str = ""


@app.get("/lifecycle/state")
async def lifecycle_state():
    """Get current lifecycle snapshot — the single source of truth."""
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    snapshot = await _lifecycle_machine.get_snapshot()
    return snapshot.model_dump()


@app.post("/lifecycle/transition")
async def lifecycle_transition(req: LifecycleTransitionRequest):
    """Request a lifecycle state transition."""
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")

    from gaia_common.utils.maintenance import is_maintenance_active
    from gaia_common.lifecycle.states import TransitionTrigger, LifecycleState

    # During maintenance, only allow transitions toward sleep, not wake
    if is_maintenance_active() and req.target in ("awake", "focusing"):
        logger.info("Lifecycle transition to %s suppressed — maintenance mode active", req.target)
        return JSONResponse(status_code=409, content={"ok": False, "error": "maintenance mode active"})

    try:
        trigger = TransitionTrigger(req.trigger)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid trigger: {req.trigger}")

    target = None
    if req.target:
        try:
            target = LifecycleState(req.target)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid target: {req.target}")

    result = await _lifecycle_machine.transition(trigger, target, req.reason)
    status = 200 if result.ok else 409
    return JSONResponse(status_code=status, content=result.model_dump())


@app.get("/lifecycle/transitions")
async def lifecycle_transitions():
    """Get available transitions from current state."""
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    return await _lifecycle_machine.get_available_transitions()


@app.get("/lifecycle/history")
async def lifecycle_history(limit: int = 50):
    """Get recent transition history."""
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    records = await _lifecycle_machine.get_history(limit)
    return [r.model_dump() for r in records]


@app.post("/lifecycle/reconcile")
async def lifecycle_reconcile():
    """Force reconciliation — probe all tiers and infer actual state.

    Observe-only: probes tiers and infers the correct lifecycle state.
    If stuck in TRANSITIONING, the reconcile method handles recovery
    by inferring actual state from tier probes.
    """
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")

    result = await _lifecycle_machine.reconcile()
    return result


@app.post("/lifecycle/release_gpu")
async def lifecycle_release_gpu(request: Request):
    """9zrx: release ALL VRAM — deep-sleep the gearbox and stop the external
    VRAM tenant (prime-candidate's vLLM) behind a user-hold guard.

    The hold persists across gear changes until /lifecycle/restore_tenant
    or guard TTL expiry (doctor resurrects after that). Body (optional):
    {"ttl_seconds": int, "reason": str}.
    """
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    try:
        body = await request.json()
    except Exception:
        body = {}
    result = await _lifecycle_machine.release_gpu(
        ttl_seconds=body.get("ttl_seconds"),
        reason=body.get("reason") or "dashboard release",
    )
    return JSONResponse(status_code=200 if result.get("ok") else 409, content=result)


@app.post("/lifecycle/restore_tenant")
async def lifecycle_restore_tenant(request: Request):
    """9zrx/85mb: lift the user hold and restart a VRAM tenant container.

    Optional body {"container": name} — explicit restore overrides a
    'stopped' policy. Defaults to the primary tenant.
    """
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    try:
        body = await request.json()
    except Exception:
        body = {}
    result = await _lifecycle_machine.restore_tenant(container=body.get("container"))
    return JSONResponse(status_code=200 if result.get("ok") else 409, content=result)


@app.post("/lifecycle/tenant/{name}/start")
async def lifecycle_tenant_start(name: str, request: Request):
    """85mb: engage a GPU-tenant container for testing.

    Refused while a GPU gear is active (single-holder invariant) unless
    body {"force": true}. Body may also carry {"reason": str}.
    """
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    try:
        body = await request.json()
    except Exception:
        body = {}
    result = await _lifecycle_machine.tenant_start(
        name, force=bool(body.get("force")), reason=body.get("reason") or "api engage")
    return JSONResponse(status_code=200 if result.get("ok") else 409, content=result)


@app.post("/lifecycle/tenant/{name}/stop")
async def lifecycle_tenant_stop(name: str, request: Request):
    """85mb: stop a GPU-tenant container behind a hold guard."""
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    try:
        body = await request.json()
    except Exception:
        body = {}
    result = await _lifecycle_machine.tenant_stop(
        name, reason=body.get("reason") or "api disengage")
    return JSONResponse(status_code=200 if result.get("ok") else 409, content=result)


@app.get("/lifecycle/tiers")
async def lifecycle_tiers():
    """Get live per-tier status (probes all engines)."""
    if _lifecycle_machine is None:
        raise HTTPException(status_code=501, detail="Lifecycle machine not available")
    snapshot = await _lifecycle_machine.get_snapshot()
    return {k: v.model_dump() for k, v in snapshot.tiers.items()}


# =============================================================================
# Consciousness Matrix Endpoints
# =============================================================================

@app.get("/consciousness/matrix")
async def consciousness_matrix():
    """Get the full consciousness matrix — target vs actual for all tiers."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    return _consciousness_matrix.get_matrix()


@app.post("/consciousness/probe")
async def consciousness_probe():
    """Force-probe all tiers and return updated matrix."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    return await _consciousness_matrix.probe_all()


class ConsciousnessRequest(BaseModel):
    tier: str
    level: int  # 1=unconscious, 2=subconscious, 3=conscious

    @field_validator("level")
    @classmethod
    def validate_level(cls, v):
        if v not in (1, 2, 3):
            raise ValueError("level must be 1 (unconscious), 2 (subconscious), or 3 (conscious)")
        return v


def _maintenance_refusal(what: str, force: bool = False):
    """A 409 while maintenance mode is on: someone is using the GPU (Azrael,
    2026-12-18). /gpu/wake and /lifecycle/transition already refused, but
    these shifts didn't, and gaia-core fell back to /consciousness/focusing
    when its wake was refused: a Discord message loaded Prime anyway.
    force=1 is for an operator who means it."""
    from gaia_common.utils.maintenance import is_maintenance_active
    if force or not is_maintenance_active():
        return None
    logger.info("%s suppressed: maintenance mode active", what)
    return JSONResponse(status_code=409, content={"ok": False, "error": "maintenance mode active",
                                                  "state": "suppressed"})


@app.post("/consciousness/set")
async def consciousness_set(request: ConsciousnessRequest, force: bool = False):
    """Set a tier's target consciousness level."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    from .consciousness_matrix import ConsciousnessLevel
    level = ConsciousnessLevel(request.level)
    if level == ConsciousnessLevel.CONSCIOUS:   # onto the GPU
        refused = _maintenance_refusal(f"{request.tier} to the GPU", force)
        if refused:
            return refused
    return await _consciousness_matrix.set_target(request.tier, level)


@app.post("/consciousness/awake")
async def consciousness_awake(force: bool = False):
    """Set AWAKE configuration via lifecycle clutch protocol.

    Flow: lifecycle declares AWAKE → clutch drains → consciousness loads tiers → clutch releases.
    """
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    refused = _maintenance_refusal("AWAKE shift", force)
    if refused:
        return refused
    # Fire-and-forget — transitions go through lifecycle → execute_shift (can take minutes)
    asyncio.create_task(_consciousness_matrix.awake())
    return {"ok": True, "message": "AWAKE transition started (via lifecycle clutch)"}


@app.post("/consciousness/focusing")
async def consciousness_focusing(force: bool = False):
    """Set FOCUSING configuration via lifecycle clutch protocol.

    Flow: clutch drains Core+Nano → unloads → VRAM clear → loads Prime → clutch releases.
    """
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    refused = _maintenance_refusal("FOCUSING shift", force)
    if refused:
        return refused
    asyncio.create_task(_consciousness_matrix.focusing())
    return {"ok": True, "message": "FOCUSING transition started (via lifecycle clutch)"}


class RestingGearRequest(BaseModel):
    gear: str                 # "1" / "awake" or "2" / "focusing"
    shift_now: bool = True    # also shift there now, from awake / focusing / parked
    set_by: str = ""


@app.get("/lifecycle/resting_gear")
async def get_resting_gear():
    """The gear she rests in: where she wakes, and returns after voice,
    sleep or training (Azrael, 2026-11-10: a toggle and !gear1 / !gear2)."""
    from gaia_common.lifecycle.states import resting_state, RESTING_STATE, LifecycleState
    state = resting_state()
    return {"state": state.value, "gear": "1" if state == LifecycleState.AWAKE else "2",
            "default": RESTING_STATE.value}


@app.post("/lifecycle/resting_gear")
async def set_resting_gear(req: RestingGearRequest):
    from gaia_common.lifecycle.states import set_resting_state, LifecycleState
    choice = {"1": LifecycleState.AWAKE, "awake": LifecycleState.AWAKE,
              "2": LifecycleState.FOCUSING, "focusing": LifecycleState.FOCUSING}.get(req.gear.strip().lower())
    if choice is None:
        raise HTTPException(status_code=400, detail="gear must be 1 (awake) or 2 (focusing)")
    set_resting_state(choice, set_by=req.set_by or "api")
    shifted = None
    if req.shift_now and _consciousness_matrix is not None and _lifecycle_machine is not None:
        # Only from the everyday gears: never interrupt training, a voice
        # session or sleep; those come back to the new resting gear anyway.
        current = LifecycleState(_lifecycle_machine._snapshot.state)
        if current != choice and current in (LifecycleState.AWAKE, LifecycleState.FOCUSING,
                                             LifecycleState.PARKED):
            shift = _consciousness_matrix.awake if choice == LifecycleState.AWAKE else _consciousness_matrix.focusing
            asyncio.create_task(shift())
            shifted = choice.value
    logger.info("Resting gear set to %s by %s (shift now: %s)", choice.value, req.set_by or "api", shifted)
    return {"ok": True, "state": choice.value, "gear": "1" if choice == LifecycleState.AWAKE else "2",
            "shifting_to": shifted}


@app.post("/consciousness/sleep")
async def consciousness_sleep():
    """Set SLEEP configuration via lifecycle clutch protocol."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    asyncio.create_task(_consciousness_matrix.sleep())
    return {"ok": True, "message": "SLEEP transition started (via lifecycle clutch)"}


@app.post("/consciousness/deep-sleep")
async def consciousness_deep_sleep():
    """Set DEEP SLEEP configuration via lifecycle clutch protocol."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    asyncio.create_task(_consciousness_matrix.deep_sleep())
    return {"ok": True, "message": "DEEP SLEEP transition started (via lifecycle clutch)"}


@app.post("/consciousness/park")
async def consciousness_park():
    """Set PARKED configuration (Gear P): Core on CPU, GPU empty."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    asyncio.create_task(_consciousness_matrix.parked())
    return {"ok": True, "message": "PARKED transition started"}


@app.post("/consciousness/training")
async def consciousness_training(tier: str = "prime"):
    """Set TRAINING configuration via lifecycle clutch protocol."""
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")
    asyncio.create_task(_consciousness_matrix.training(tier))
    return {"ok": True, "message": f"TRAINING ({tier}) transition started (via lifecycle clutch)"}


def _gear_from_matrix(matrix: dict) -> tuple:
    """(gear, name) from the tiers' actual levels."""
    core_actual = matrix.get("core", {}).get("actual", "unconscious")
    prime_actual = matrix.get("prime", {}).get("actual", "unconscious")
    if core_actual == "conscious":
        return "1", "AWAKE (Operator)"
    if prime_actual == "conscious":
        return "2", "FOCUSING (Sovereign)"
    if core_actual == "subconscious":
        return "P", "PARKED (Sentinel)"
    if core_actual == "unconscious" and prime_actual == "unconscious":
        return "0", "DEEP SLEEP"
    return "?", "TRANSITIONING"


# yj81.1: the gear each lifecycle state names. gaia-core routes by the
# lifecycle, so the gear reported here waits for it: Core reached the GPU
# 9 s before the lifecycle synced (after Prime's CPU load), and a turn sent
# on "gear 1" went to Prime's CPU copy (2026-12-28). Meditation and the
# clutch's own "transitioning" aren't checked.
_LIFECYCLE_GEAR = {"awake": "1", "listening": "1", "focusing": "2",
                   "parked": "P", "sleep": "P", "deep_sleep": "0"}


def _gear_agreeing_with_lifecycle(gear: str, name: str, lifecycle_state: Optional[str]) -> tuple:
    """(gear, name, lifecycle_gear): TRANSITIONING while the tiers show one
    gear and the lifecycle names another."""
    want = _LIFECYCLE_GEAR.get(str(lifecycle_state or "").lower())
    if want is not None and gear in _LIFECYCLE_GEAR.values() and gear != want:
        return "?", "TRANSITIONING", want
    return gear, name, want


@app.get("/consciousness/gear")
async def consciousness_gear():
    """Get current gear status with VRAM estimates and tier states.

    Returns the current lifecycle gear, measured VRAM figures, and
    available transitions — a single-glance dashboard view.
    """
    if _consciousness_matrix is None:
        raise HTTPException(status_code=501, detail="Consciousness matrix not initialized")

    matrix = _consciousness_matrix.get_matrix()
    core_actual = matrix.get("core", {}).get("actual", "unconscious")
    prime_actual = matrix.get("prime", {}).get("actual", "unconscious")
    gear, name = _gear_from_matrix(matrix)
    matrix_gear = gear
    lifecycle_state = None
    try:
        if _lifecycle_machine is not None:
            lifecycle_state = str(getattr(_lifecycle_machine._snapshot.state, "value",
                                          _lifecycle_machine._snapshot.state))
    except Exception:
        logger.debug("gear: lifecycle state unreadable", exc_info=True)
    gear, name, _ = _gear_agreeing_with_lifecycle(gear, name, lifecycle_state)

    # Try to get gear metadata from states module
    gear_info = {}
    try:
        from gaia_common.lifecycle.states import get_gear_info, LifecycleState
        state_map = {"1": "awake", "2": "focusing", "P": "parked", "0": "deep_sleep"}
        if gear in state_map:
            gear_info = get_gear_info(LifecycleState(state_map[gear]))
    except Exception:
        pass

    return {
        "gear": gear,
        "name": name,
        "vram_estimate_mb": gear_info.get("vram_estimate_mb"),
        "description": gear_info.get("description", ""),
        "matrix_gear": matrix_gear,
        "lifecycle": lifecycle_state,
        "matrix": matrix,
    }


# =============================================================================
# Entry Point
# =============================================================================

def main():
    """Run the orchestrator service."""
    import uvicorn
    config = get_config()
    uvicorn.run(
        "gaia_orchestrator.main:app",
        host=config.host,
        port=config.port,
        reload=config.debug,
    )



# =============================================================================
# Host bridge (8xr4.28): WSL <-> Windows. Spec: knowledge/blueprints/HOST_BRIDGE.md
# =============================================================================

def _make_host_bridge(config):
    from .host_bridge import HostBridge

    audio_slept = {"v": False}
    # Was gaia-audio awake (unmuted, models on the GPU) before we released it?
    # Restore wakes it only on a definite yes: waking a sleeping audio service
    # unmutes the microphone and loads ~1.8 GB, which a gear restore must
    # never do on its own (2026-12-07). Unknown (e.g. orchestrator restarted
    # in between) means leave it asleep.
    audio_was_awake = {"v": False}

    def matrix() -> dict:
        return _consciousness_matrix.get_matrix() if _consciousness_matrix else {}

    def current_gear() -> str:
        return _gear_from_matrix(matrix())[0] if _consciousness_matrix else "?"

    def system_holds() -> list:
        holds = []
        cm = _consciousness_matrix
        if cm is not None and cm._is_meditation_active():
            holds.append({"id": "sys:meditation", "holder": "orchestrator",
                          "reason": "training (MEDITATION): study owns the GPU"})
        for tier, st in matrix().items():
            if st.get("transitioning"):
                holds.append({"id": f"sys:shift:{tier}", "holder": "orchestrator",
                              "reason": f"{tier} is changing gear"})
        return holds

    def gpu_free() -> bool:
        # The orchestrator's belief; the Windows helper verifies it against
        # the WSL VM's own GPU memory before it sleeps the machine.
        m = matrix()
        tiers_out = bool(m) and all(st.get("actual") == "unconscious"
                                    and not st.get("transitioning") for st in m.values())
        return tiers_out and audio_slept["v"]

    async def prepare():
        if _consciousness_matrix is not None:
            await _consciousness_matrix.deep_sleep()
        if _gpu_manager is not None:
            audio_was_awake["v"] = await _gpu_manager.audio_awake()
            audio_slept["v"] = await _gpu_manager.sleep_audio()

    async def restore(gear: str):
        cm = _consciousness_matrix
        if _gpu_manager is not None and audio_was_awake["v"]:
            await _gpu_manager.wake_audio()
        audio_was_awake["v"] = False
        audio_slept["v"] = False
        if cm is None:
            return
        if gear == "1":
            await cm.awake()
        elif gear == "2":
            await cm.focusing()
        elif gear == "P":
            await cm.parked()

    # Sleep consent (8xr4.2): gaia-core reads the facts, or asks her.
    core = (getattr(config, "core_url", "") or "http://gaia-core:6415").rstrip("/")

    async def ask_consent(idle_s: float, facts_only: bool) -> dict:
        import httpx
        async with httpx.AsyncClient(timeout=30.0 if facts_only else 620.0) as client:
            r = await client.post(f"{core}/sleep/host-consent",
                                  json={"idle_s": idle_s, "facts_only": facts_only})
            r.raise_for_status()
            return r.json()

    async def pause_tasks(ttl_s: float):
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(f"{core}/sleep/host-pause", json={"ttl_s": ttl_s, "reason": "host sleep consent"})

    async def resume_tasks():
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(f"{core}/sleep/host-resume", json={})

    return HostBridge(Path(config.state_dir).parent / "host_bridge" / "state.json",
                      system_holds=system_holds, gpu_free=gpu_free,
                      current_gear=current_gear, prepare=prepare, restore=restore,
                      ask_consent=ask_consent, pause_tasks=pause_tasks, resume_tasks=resume_tasks)


from .host_bridge import make_router as _host_bridge_router  # noqa: E402

app.include_router(_host_bridge_router(lambda: _host_bridge))


if __name__ == "__main__":
    main()

