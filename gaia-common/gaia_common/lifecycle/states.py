"""
Lifecycle state definitions — the single source of truth for GAIA's GPU lifecycle.

Sovereign Duality Gearbox — Pure Gemma 4 Edition
=================================================

States map to "gears" in the transmission metaphor:

  Gear 0  = OFF          All containers stopped. 0 GPU. (~415 MB host baseline)
  Gear P  = PARKED       Core on CPU (GGUF). GPU empty. Sentinel standby.
  Gear 1  = AWAKE        Core E4B on GPU (NF4, ~8.8 GB). Prime on CPU (GGUF).
  Gear 2  = FOCUSING     Prime on GPU (~6.4 GB). Core on CPU. The resting gear (RESTING_STATE).
  ---
  SLEEP                  Core on CPU. Prime unloaded. Low-power standby.
  DEEP_SLEEP             Everything unloaded. GPU empty. Groq fallback only.
  MEDITATION             Study owns GPU for training. All cognitive tiers off.
  LISTENING              AWAKE + audio STT active.

The "clutch" is not a state — it's the transition protocol itself:
  1. Capture context (Neural Handoff)
  2. Unload active GPU tier
  3. Load target tier
  4. Replay context into new backend

VRAM budget (RTX 5080 16GB; which models these are is read from the engines
and /models/LINEAGE.json, not written here):
  Core on GPU (gaia_cpp Q6_K + projector + MTP): ~12.8 GB (12.95 of 16.3 measured 2026-11-10)
  Prime on GPU (NF4):                            ~4.6 GB
  Both on GPU simultaneously: not feasible on 16 GB
"""

import json
import os
import time
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set


class LifecycleState(str, Enum):
    """Primary lifecycle states for GAIA's GPU allocation.

    Sovereign Duality: two-tier architecture (Core + Prime), Nano deprecated.
    """
    AWAKE = "awake"              # Gear 1: Core E4B on GPU (~8.8 GB). Prime on CPU.
    LISTENING = "listening"      # Gear 1+: AWAKE with audio STT active.
    FOCUSING = "focusing"        # Gear 2: Prime on GPU (~4.6 GB). Core on CPU.
    MEDITATION = "meditation"    # Study owns GPU for training. All cognitive tiers off.
    SLEEP = "sleep"              # Core on CPU. Prime unloaded. GPU empty.
    DEEP_SLEEP = "deep_sleep"    # Everything unloaded. GPU empty. Groq fallback only.
    PARKED = "parked"            # Gear P: Core on CPU (GGUF). GPU empty. Pre-warmed sentinel.
    TRANSITIONING = "transitioning"  # Clutch engaged — handoff in progress.


class TransitionTrigger(str, Enum):
    """Events that trigger lifecycle state transitions."""
    IDLE_TIMEOUT = "idle_timeout"            # No user activity for threshold minutes
    WAKE_SIGNAL = "wake_signal"              # Message received during sleep/park
    VOICE_JOIN = "voice_join"                # User joined Discord voice channel
    VOICE_LEAVE = "voice_leave"              # User left Discord voice channel
    ESCALATION_NEEDED = "escalation_needed"  # Complex query requires Prime (Gear 1→2)
    TASK_COMPLETE = "task_complete"           # Prime finished, downshift (Gear 2→1)
    TRAINING_SCHEDULED = "training_scheduled" # Study needs GPU for QLoRA/merge
    TRAINING_COMPLETE = "training_complete"   # Study finished training
    USER_REQUEST = "user_request"            # Manual transition from dashboard/API
    EXTENDED_IDLE = "extended_idle"           # Long idle → deeper sleep
    PREEMPT = "preempt"                      # Unused since 6fez: nothing pre-empts MEDITATION
    ENGAGE_CLUTCH = "engage_clutch"          # Shift from PARKED → AWAKE (Gear P→1)
    BOOT_TO_PARK = "boot_to_park"            # Initial system boot into PARKED state


class TierExpectation:
    """Expected state of a tier in a given lifecycle state."""
    __slots__ = ("device", "required")

    def __init__(self, device: str, required: bool = True):
        self.device = device      # "gpu", "cpu", "unloaded"
        self.required = required  # Must this tier be in this state?

    def __repr__(self):
        return f"TierExpectation({self.device}, required={self.required})"


# ── Transition Table ──────────────────────────────────────────────────────────
# Dict[source_state] → Dict[trigger] → target_state
# USER_REQUEST can target multiple states, handled specially in validate_transition.
#
# Sovereign Duality transition map:
#
#   OFF ──boot──→ PARKED ──clutch──→ AWAKE ←──task_complete── FOCUSING
#                    ↑                 │                          ↑
#                    │              escalation                    │
#                    │                 └────────────────────────→─┘
#                    │              idle_timeout
#                    ├──────────────────┘
#                    │
#                    └──extended_idle──→ DEEP_SLEEP

# The gear she wakes into and comes back to. Prime is the default voice until a
# new Core is found: Prime matched or beat Core on every yardstick and on speed
# (Azrael, 2026-11-04; 2qus). Gear 1 stays one explicit request away.
RESTING_STATE = LifecycleState(os.getenv("GAIA_RESTING_GEAR", LifecycleState.FOCUSING.value))

# The resting gear is a setting she can be told to change (Azrael, 2026-11-10:
# "!gear1" / "!gear2" in chat, a toggle in the web chat). RESTING_STATE above
# is the default; set_resting_state() persists a choice, which every
# transition back to rest (below) reads at the time it happens.
RESTING_CHOICES = (LifecycleState.AWAKE, LifecycleState.FOCUSING)  # gear 1, gear 2
RESTING_GEAR_FILE = Path(os.getenv("GAIA_RESTING_GEAR_FILE", "/shared/orchestrator/resting_gear.json"))


def resting_state() -> LifecycleState:
    """The gear she rests in now: the persisted choice, else the default."""
    try:
        state = LifecycleState(json.loads(RESTING_GEAR_FILE.read_text())["state"])
        if state in RESTING_CHOICES:
            return state
    except Exception:
        pass
    return RESTING_STATE


def set_resting_state(state: LifecycleState, set_by: str = "") -> LifecycleState:
    """Persist the resting gear (gear 1 = AWAKE, gear 2 = FOCUSING)."""
    state = LifecycleState(state)
    if state not in RESTING_CHOICES:
        raise ValueError(f"resting gear must be awake (1) or focusing (2), not {state.value}")
    RESTING_GEAR_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESTING_GEAR_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"state": state.value, "set_by": set_by, "set_at": time.time()}))
    tmp.replace(RESTING_GEAR_FILE)
    return state

TRANSITIONS: Dict[LifecycleState, Dict[TransitionTrigger, LifecycleState]] = {
    LifecycleState.AWAKE: {
        TransitionTrigger.VOICE_JOIN: LifecycleState.LISTENING,
        TransitionTrigger.ESCALATION_NEEDED: LifecycleState.FOCUSING,
        TransitionTrigger.IDLE_TIMEOUT: LifecycleState.PARKED,
        TransitionTrigger.TRAINING_SCHEDULED: LifecycleState.MEDITATION,
        # USER_REQUEST handled in validate_transition
    },
    LifecycleState.LISTENING: {
        TransitionTrigger.VOICE_LEAVE: RESTING_STATE,
        TransitionTrigger.ESCALATION_NEEDED: LifecycleState.FOCUSING,
    },
    LifecycleState.FOCUSING: {
        TransitionTrigger.TASK_COMPLETE: LifecycleState.AWAKE,
        TransitionTrigger.VOICE_JOIN: LifecycleState.LISTENING,
        TransitionTrigger.TRAINING_SCHEDULED: LifecycleState.MEDITATION,
        TransitionTrigger.IDLE_TIMEOUT: LifecycleState.PARKED,
    },
    # Nothing interrupts training (Azrael, 2026-11-07, 6fez): a background
    # journal task's Prime call woke the GPU 12 minutes into a 12B training run
    # and Prime sat beside it for two hours. Only TRAINING_COMPLETE ends it here;
    # an explicit park/awake still sets the state directly. Work that needs Prime
    # meanwhile skips its turn or goes to Core on the CPU.
    LifecycleState.MEDITATION: {
        TransitionTrigger.TRAINING_COMPLETE: RESTING_STATE,
    },
    LifecycleState.SLEEP: {
        TransitionTrigger.WAKE_SIGNAL: RESTING_STATE,
        TransitionTrigger.EXTENDED_IDLE: LifecycleState.DEEP_SLEEP,
        TransitionTrigger.TRAINING_SCHEDULED: LifecycleState.MEDITATION,
        TransitionTrigger.USER_REQUEST: LifecycleState.PARKED,
    },
    LifecycleState.DEEP_SLEEP: {
        TransitionTrigger.WAKE_SIGNAL: RESTING_STATE,
        TransitionTrigger.USER_REQUEST: LifecycleState.PARKED,
    },
    LifecycleState.PARKED: {
        TransitionTrigger.WAKE_SIGNAL: RESTING_STATE,
        TransitionTrigger.ENGAGE_CLUTCH: RESTING_STATE,
        TransitionTrigger.TRAINING_SCHEDULED: LifecycleState.MEDITATION,
        TransitionTrigger.EXTENDED_IDLE: LifecycleState.DEEP_SLEEP,
    },
    LifecycleState.TRANSITIONING: {
        # No triggers — transitions out are handled by the machine itself
    },
}

# Transitions that go back to rest: resolved to resting_state() when they
# happen, so a changed setting applies without a restart. (The table above
# holds the default for readers of the static table.)
RESTING_TRANSITIONS: Set[tuple] = {
    (LifecycleState.LISTENING, TransitionTrigger.VOICE_LEAVE),
    (LifecycleState.MEDITATION, TransitionTrigger.TRAINING_COMPLETE),
    (LifecycleState.SLEEP, TransitionTrigger.WAKE_SIGNAL),
    (LifecycleState.DEEP_SLEEP, TransitionTrigger.WAKE_SIGNAL),
    (LifecycleState.PARKED, TransitionTrigger.WAKE_SIGNAL),
    (LifecycleState.PARKED, TransitionTrigger.ENGAGE_CLUTCH),
}

# States reachable via USER_REQUEST from each state
USER_REQUEST_TARGETS: Dict[LifecycleState, Set[LifecycleState]] = {
    LifecycleState.AWAKE: {
        LifecycleState.FOCUSING, LifecycleState.SLEEP,
        LifecycleState.DEEP_SLEEP, LifecycleState.MEDITATION,
        LifecycleState.PARKED,
    },
    LifecycleState.LISTENING: {
        LifecycleState.AWAKE, LifecycleState.FOCUSING,
    },
    LifecycleState.FOCUSING: {
        LifecycleState.AWAKE, LifecycleState.SLEEP, LifecycleState.DEEP_SLEEP,
        LifecycleState.PARKED,
    },
    LifecycleState.MEDITATION: {
        LifecycleState.AWAKE, LifecycleState.FOCUSING,
    },
    LifecycleState.SLEEP: {
        LifecycleState.AWAKE, LifecycleState.FOCUSING, LifecycleState.DEEP_SLEEP, LifecycleState.PARKED,
    },
    LifecycleState.DEEP_SLEEP: {
        LifecycleState.AWAKE, LifecycleState.FOCUSING, LifecycleState.SLEEP, LifecycleState.PARKED,
    },
    LifecycleState.PARKED: {
        LifecycleState.AWAKE, LifecycleState.FOCUSING,
        LifecycleState.SLEEP, LifecycleState.DEEP_SLEEP,
        LifecycleState.MEDITATION,
    },
    LifecycleState.TRANSITIONING: set(),
}


# ── Tier Expectations Per State ───────────────────────────────────────────────
# Defines what each tier should look like in each lifecycle state.
# The lifecycle machine uses this to determine which load/unload actions to take.
#
# Sovereign Duality: Nano is deprecated. Only Core and Prime are active tiers.
# Nano entries kept as "unloaded" for backward compatibility with probes.

TIER_EXPECTATIONS: Dict[LifecycleState, Dict[str, TierExpectation]] = {
    # Gear 1: Core on GPU (~8.8 GB), Prime on CPU for fallback
    LifecycleState.AWAKE: {
        "core":  TierExpectation("gpu", required=True),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("cpu", required=False),
        "study": TierExpectation("unloaded", required=False),
    },
    # Gear 1+: Same as AWAKE with audio active
    LifecycleState.LISTENING: {
        "core":  TierExpectation("gpu", required=True),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("cpu", required=False),
        "study": TierExpectation("unloaded", required=False),
    },
    # Gear 2: Prime on GPU (~4.6 GB), Core drops to CPU
    LifecycleState.FOCUSING: {
        "core":  TierExpectation("cpu", required=True),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("gpu", required=True),
        "study": TierExpectation("unloaded", required=False),
    },
    # Training: Study owns GPU, everything else off
    LifecycleState.MEDITATION: {
        "core":  TierExpectation("unloaded", required=False),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("unloaded", required=False),
        "study": TierExpectation("gpu", required=True),
    },
    # Low-power: Core on CPU, Prime unloaded
    LifecycleState.SLEEP: {
        "core":  TierExpectation("cpu", required=True),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("unloaded", required=False),
        "study": TierExpectation("unloaded", required=False),
    },
    # Everything off — Groq/API fallback only
    LifecycleState.DEEP_SLEEP: {
        "core":  TierExpectation("unloaded", required=False),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("unloaded", required=False),
        "study": TierExpectation("unloaded", required=False),
    },
    # Gear P: Core on CPU (sentinel), GPU empty for fast clutch-in
    LifecycleState.PARKED: {
        "core":  TierExpectation("cpu", required=True),
        "nano":  TierExpectation("unloaded", required=False),
        "prime": TierExpectation("unloaded", required=False),
        "study": TierExpectation("unloaded", required=False),
    },
    LifecycleState.TRANSITIONING: {
        # No expectations — clutch engaged, handoff in progress
    },
}


# ── Gear Metadata ────────────────────────────────────────────────────────────
# Human-readable gear descriptions for dashboards and logging.

GEAR_INFO: Dict[LifecycleState, dict] = {
    LifecycleState.PARKED: {
        "gear": "P", "name": "Parked",
        "description": "Sentinel standby. Core on CPU (GGUF). GPU empty.",
        "vram_estimate_mb": 0,
    },
    LifecycleState.AWAKE: {
        "gear": "1", "name": "Operator",
        "description": "Core on GPU (gaia_cpp: Q6_K + projector + MTP, q8_0 KV). Rapid chat, vision, audio, tools.",
        # Core's own allocation, measured 2026-11-10 (frlp): ~12.5 GB.
        "vram_estimate_mb": 12800,
    },
    LifecycleState.LISTENING: {
        "gear": "1+", "name": "Operator + Audio",
        "description": "AWAKE with active audio STT pipeline.",
        # Same Core; gaia-audio's ASR (~1.8 GB) is outside the tier tally and
        # counts as external. Whole card measured 15.4 of 16.3 GB (h6mo).
        "vram_estimate_mb": 12800,
    },
    LifecycleState.FOCUSING: {
        "gear": "2", "name": "Sovereign",
        "description": "Prime on GPU (NF4). Deep reasoning.",
        "vram_estimate_mb": 4600,
    },
    LifecycleState.MEDITATION: {
        "gear": "T", "name": "Training",
        "description": "Study owns GPU for QLoRA/merge. All tiers off.",
        "vram_estimate_mb": 0,  # study manages its own VRAM
    },
    LifecycleState.SLEEP: {
        "gear": "S", "name": "Sleep",
        "description": "Core on CPU. Prime unloaded. Low-power standby.",
        "vram_estimate_mb": 0,
    },
    LifecycleState.DEEP_SLEEP: {
        "gear": "0", "name": "Deep Sleep",
        "description": "Everything unloaded. Groq/API fallback only.",
        "vram_estimate_mb": 0,
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def validate_transition(
    current: LifecycleState,
    trigger: TransitionTrigger,
    target: Optional[LifecycleState] = None,
) -> Optional[LifecycleState]:
    """Validate and resolve a transition. Returns target state or None if invalid.

    For USER_REQUEST triggers, `target` must be specified.
    For all other triggers, the target is determined by the transition table.
    """
    if current == LifecycleState.TRANSITIONING:
        return None  # Can't transition while already transitioning

    if trigger == TransitionTrigger.USER_REQUEST:
        if target is None:
            return None
        valid_targets = USER_REQUEST_TARGETS.get(current, set())
        return target if target in valid_targets else None

    if (current, trigger) in RESTING_TRANSITIONS:
        return resting_state()
    table = TRANSITIONS.get(current, {})
    return table.get(trigger)


def available_transitions(current: LifecycleState) -> List[dict]:
    """Return list of available transitions from the current state.

    Each item: {"trigger": str, "target": str} or
               {"trigger": "user_request", "targets": [str, ...]}
    """
    if current == LifecycleState.TRANSITIONING:
        return []

    result = []
    table = TRANSITIONS.get(current, {})
    for trigger, target in table.items():
        if (current, trigger) in RESTING_TRANSITIONS:
            target = resting_state()
        result.append({
            "trigger": trigger.value,
            "target": target.value,
        })

    # Add user_request targets
    user_targets = USER_REQUEST_TARGETS.get(current, set())
    if user_targets:
        result.append({
            "trigger": TransitionTrigger.USER_REQUEST.value,
            "targets": sorted(t.value for t in user_targets),
        })

    return result


def get_gear_info(state: LifecycleState) -> dict:
    """Return gear metadata for a lifecycle state."""
    return GEAR_INFO.get(state, {
        "gear": "?", "name": state.value,
        "description": "Unknown state",
        "vram_estimate_mb": 0,
    })
