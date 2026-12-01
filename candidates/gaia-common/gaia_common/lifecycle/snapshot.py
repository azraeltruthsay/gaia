"""
Lifecycle snapshot models — shared state representation.

These pydantic models are the canonical format for lifecycle state,
returned by the orchestrator's /lifecycle/* endpoints and consumed
by gaia-core, gaia-web, and the dashboard.
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from gaia_common.lifecycle.states import LifecycleState, TransitionTrigger


class TierLiveStatus(BaseModel):
    """Live status of a single cognitive tier."""
    device: str = "unloaded"        # "gpu", "cpu", "unloaded"
    model_loaded: bool = False
    model_path: str = ""
    vram_mb: int = 0
    managed: bool = False           # Using managed engine (subprocess isolation)?
    healthy: bool = False           # Health endpoint responded?
    endpoint: str = ""              # Engine endpoint URL
    loading: bool = False           # uxfh: engine /health mode=loading (a load in progress)


class TransitionRecord(BaseModel):
    """Record of a completed lifecycle transition."""
    from_state: str
    to_state: str
    trigger: str
    reason: str = ""
    target: Optional[str] = None    # For user_request: explicit target
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    elapsed_s: float = 0.0
    actions: List[str] = Field(default_factory=list)  # e.g. ["core:unload_gpu", "prime:load_gpu"]
    error: Optional[str] = None


class LifecycleSnapshot(BaseModel):
    """Complete lifecycle state snapshot — the single source of truth."""
    state: LifecycleState = LifecycleState.AWAKE

    # Audio capability flags (not separate states)
    audio_stt: bool = False         # STT model loaded (1.8GB)
    audio_tts: bool = False         # TTS model loaded (4.3GB)

    # Per-tier live status
    tiers: Dict[str, TierLiveStatus] = Field(default_factory=lambda: {
        "core": TierLiveStatus(),
        "prime": TierLiveStatus(),
        "study": TierLiveStatus(),
    })

    @field_validator("tiers", mode="before")
    @classmethod
    def _drop_retired_tiers(cls, v):
        # gaia-nano was retired (Sovereign Duality); saved snapshots still list it
        return {k: t for k, t in v.items() if k != "nano"} if isinstance(v, dict) else v

    # GPU memory — tracked-tier estimate (sum of GAIA tiers' reported vram_mb)
    vram_total_mb: int = 15833      # RTX 5080 usable
    vram_used_mb: int = 0
    vram_free_mb: int = 15833

    # GPU memory — measured (pynvml). None when telemetry is unavailable.
    # actual = what the card really holds; external = actual minus tracked
    # GAIA tiers (the vLLM tenant, STT, games, desktop, driver overhead).
    vram_actual_used_mb: Optional[int] = None
    vram_actual_free_mb: Optional[int] = None
    vram_external_mb: Optional[int] = None

    # VRAM tenant (yirf): the primary external holder and its guard status.
    # {container, running, guard_active, guard_reason, hold}
    vram_tenant: Optional[Dict] = None

    # GPU tenant registry (85mb): all known GPU-capable non-tier containers.
    # Each: {container, running, kind, engine_device, holds_gpu,
    #        guard_active, hold, policy}
    vram_tenants: List[Dict] = Field(default_factory=list)

    # Single-holder invariant (85mb): exactly one of Core/Prime/
    # Core-Candidate/Prime-Candidate may hold GPU VRAM at a time.
    gpu_holders: List[str] = Field(default_factory=list)
    gpu_single_holder_ok: bool = True

    # Transition metadata (populated during TRANSITIONING)
    transition_from: Optional[LifecycleState] = None
    transition_to: Optional[LifecycleState] = None
    transition_phase: Optional[str] = None  # e.g. "unloading_core", "loading_prime"
    transition_error: Optional[str] = None

    # Timestamps
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_transition_at: Optional[datetime] = None
    last_transition_trigger: Optional[str] = None

    # Recent history
    history: List[TransitionRecord] = Field(default_factory=list)

    class Config:
        use_enum_values = True


class TransitionResult(BaseModel):
    """Result of a transition request."""
    ok: bool
    from_state: str = ""
    to_state: str = ""
    trigger: str = ""
    elapsed_s: float = 0.0
    actions: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    snapshot: Optional[LifecycleSnapshot] = None
