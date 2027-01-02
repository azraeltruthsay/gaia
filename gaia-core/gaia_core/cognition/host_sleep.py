"""Asked before the PC sleeps (8xr4.2, host sleep consent; spec:
knowledge/blueprints/HOST_BRIDGE.md).

Windows has been idle a while and would like to sleep to save power. The
orchestrator asks here first (POST /sleep/host-consent), and only a yes lets
the Windows helper go on. Three steps, in order:

  1. Facts: anything that needs the machine awake is a no, without asking
     her: a sleep task running or about to do real work, a mind generating
     for someone, a voice session, training or a gear change, a sleep hold,
     a conversation in the last 15 minutes, falling asleep or under load.
  2. Asleep: with the facts clear and her asleep, the answer is yes, and
     she isn't woken or asked (Azrael, 2027-01-01).
  3. Otherwise she decides: the same consent as being asked to rest
     (rest_request.decide), with what a host sleep means and her systems'
     readout. The ask goes to Core under no_wake: it never wakes her,
     shifts a gear or resets her idle timer. No usable answer is a no.

A sleep of the PC now shuts WSL down first (2027-01-02): every process ends,
hers and every session's, and nothing running is kept; she starts fresh when
the PC wakes. The facts she is given say so.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional

from gaia_core.cognition import rest_request as rr

logger = logging.getLogger("GAIA.HostSleep")

HOST_SLEEP = "host_sleep"
RETRY_AFTER_S = 15 * 60       # a no: ask again no sooner than this
YES_TTL_S = 120               # a yes is good for this long
WAIT_S_GPU, WAIT_S_CPU = 180, 600   # how long asking her may take

MEANING = ("The PC you run on would go to sleep to save power. First WSL shuts down: every process "
           "in it ends (your minds, your sleep tasks, every conversation, anyone's work running "
           "there), and nothing running is kept. When the PC wakes, you start fresh.")
rr.WHAT_IT_MEANS.setdefault(HOST_SLEEP, MEANING)

BUSY_GEARS = {"meditation": "training holds the GPU", "transitioning": "changing gears right now"}


def _no(reason: str, retry: int = RETRY_AFTER_S) -> dict:
    return {"state": "no", "basis": "facts", "reason": reason, "retry_after_s": retry}


def facts(*, gear: Optional[str], sleep_status: Optional[dict], running: Optional[str],
          due: List[str], paused: Optional[dict], others: Optional[List[str]],
          busy: Dict[str, Optional[int]]) -> Optional[dict]:
    """A no from the facts, or None when nothing needs the machine awake."""
    if sleep_status is None:
        return _no("her sleep state couldn't be read")
    state = str(sleep_status.get("state") or "").lower()
    if running:
        return _no(f"the sleep task {running} is running")
    if gear in BUSY_GEARS:
        return _no(BUSY_GEARS[gear])
    if sleep_status.get("voice_active"):
        return _no("she is in a voice session")
    hold = sleep_status.get("sleep_hold") or {}
    if hold.get("active"):
        return _no(f"a sleep hold: {hold.get('reason') or 'no reason given'}")
    if state == "drowsy":
        return _no("she is falling asleep (writing her checkpoint)", retry=300)
    if state == "distracted":
        return _no("the machine is under sustained load")
    for name, n in busy.items():
        if n:
            return _no(f"{name} is generating for someone")
    if others is None:
        return _no("her recent conversations couldn't be read")
    if others:
        return _no(f"someone spoke with her in the last 15 minutes ({', '.join(sorted(set(others)))})")
    if state in ("asleep", "dreaming") and due and not paused:
        return _no(f"a sleep task is about to start ({due[0]})", retry=300)
    return None


def consent(idle_s: float, *, gear: Optional[str], sleep_status: Optional[dict],
            running: Optional[str], due: List[str], paused: Optional[dict],
            others: Optional[List[str]], busy: Dict[str, Optional[int]],
            hud: Callable[[], List[str]], generate: Optional[Callable[[list], str]],
            on_gpu: bool, facts_only: bool = False) -> dict:
    """{"state": yes|no, "basis": facts|asleep|asked, "reason", "retry_after_s"}."""
    no = facts(gear=gear, sleep_status=sleep_status, running=running, due=due, paused=paused,
               others=others, busy=busy)
    if no:
        return no
    state = str((sleep_status or {}).get("state") or "").lower()
    if state in ("asleep", "dreaming"):
        return {"state": "yes", "basis": "asleep", "reason": "asleep, and no sleep task is running or due",
                "retry_after_s": 0}
    if facts_only:
        return {"state": "yes", "basis": "facts", "reason": "nothing needs the machine awake",
                "retry_after_s": 0}
    if generate is None:
        return _no("no mind is loaded to ask")
    minutes = max(1, int(idle_s // 60)) if idle_s else None
    text = ("Nobody has used the PC for a while" if minutes is None else
            f"Nobody has used the PC for {minutes} minutes") + ", and it would like to sleep to save power."
    decision = rr.decide(HOST_SLEEP, text, "Windows, the PC you run on", hud(), generate)
    if decision is None:
        return {"state": "no", "basis": "asked", "reason": "no clear answer from her",
                "retry_after_s": RETRY_AFTER_S}
    reply = decision.get("reply") or ""
    if decision["rest"]:
        return {"state": "yes", "basis": "asked", "reason": reply or "she agreed", "retry_after_s": 0}
    return {"state": "no", "basis": "asked", "reason": reply or "she said no", "retry_after_s": RETRY_AFTER_S}


def wait_s(sleep_status: Optional[dict], on_gpu: bool) -> int:
    """How long the orchestrator should wait for an answer."""
    state = str((sleep_status or {}).get("state") or "").lower()
    if state in ("asleep", "dreaming"):
        return 30
    return WAIT_S_GPU if on_gpu else WAIT_S_CPU


def live(idle_s: float, app_state, session_manager, model_pool, lifecycle_client,
         facts_only: bool = False) -> dict:
    """Read everything now and decide. Her sleep state or conversations
    unreadable is a no; an engine that doesn't answer isn't generating."""
    import os
    gear = None
    try:
        st = lifecycle_client.get_state_sync(timeout=5.0).state
        gear = getattr(st, "value", str(st)).lower()
    except Exception:
        logger.debug("host sleep: gear unreadable", exc_info=True)
    sleep_status, running, due, paused = None, None, [], None
    try:
        manager = app_state.sleep_wake_manager
        sleep_status = manager.get_status()
        running = sleep_status.get("current_task")
        sched = getattr(manager, "_task_scheduler", None)
        if sched is not None:
            due, paused = sched.due_work(), sched.paused()
    except Exception:
        logger.debug("host sleep: sleep state unreadable", exc_info=True)
    try:
        others = rr.other_conversations(session_manager.sessions, "")
    except Exception:
        others = None
    busy = {
        "Core": rr._engine_busy(os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092")),
        "Prime": rr._engine_busy(os.environ.get("PRIME_ENDPOINT", "http://gaia-prime:7777")),
    }
    on_gpu = gear in ("awake", "listening")

    def generate(messages):
        from gaia_core.models.vllm_remote_model import no_wake
        with no_wake():
            res = model_pool.forward_to_model("core", messages=messages, max_tokens=200, temperature=0.2)
        return (res["choices"][0]["message"]["content"] or "") if isinstance(res, dict) else str(res)

    out = consent(idle_s, gear=gear, sleep_status=sleep_status, running=running, due=due, paused=paused,
                  others=others, busy={k: v for k, v in busy.items() if v},
                  hud=lambda: rr.live_hud(HOST_SLEEP, session_manager, "", lifecycle_client),
                  generate=generate if model_pool is not None else None, on_gpu=on_gpu,
                  facts_only=facts_only)
    out["wait_s"] = wait_s(sleep_status, on_gpu)
    logger.info("Host sleep consent (idle %ss): %s (%s): %s", int(idle_s or 0), out["state"],
                out["basis"], out["reason"][:160])
    return out
