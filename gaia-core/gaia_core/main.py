"""
gaia-core FastAPI application entry point.

Provides the HTTP API for the cognitive loop service.
This is The Brain - Cognitive loop and reasoning.
"""

import asyncio
import os
import logging
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import json

# Persistent file logging — writes to /logs/gaia-core.log (mounted volume)
try:
    from gaia_common.utils import setup_logging, install_health_check_filter
    _log_level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    setup_logging(log_dir="/logs", level=_log_level, service_name="gaia-core")
    install_health_check_filter()
except ImportError:
    logging.basicConfig(level=logging.INFO)

from gaia_core.models.turn_context import carry_turn, clear_turn, set_turn

logger = logging.getLogger("GAIA.Core.API")

# ecnc: a reply grounded on a tool's result. At the config defaults (0.7,
# 8192 tokens) Core free-wrote pages of invented backstory about a fetched
# passage; a summary needs a cooler, shorter run.
_CONT_TEMPERATURE = 0.3
_CONT_MAX_TOKENS = 1024
# A continuation that writes less than this before calling a tool again
# only announced what it was about to do; the clean-slate retry answers.
_CONT_PREAMBLE_CHARS = 120

try:
    from gaia_common.utils.error_logging import log_gaia_error
except ImportError:
    def log_gaia_error(lgr, code, detail="", **kw):
        lgr.error("[%s] %s", code, detail)

# Global references for the cognitive system
_agent_core = None
_ai_manager = None
# Serialise cognitive turns — only one run_turn at a time to prevent
# model contention (GPU/CPU) and keep response times predictable.
_turn_semaphore = asyncio.Semaphore(1)


class AIManagerShim:
    """
    A lightweight shim providing the interface AgentCore expects from ai_manager.

    AgentCore requires:
    - model_pool: The ModelPool instance
    - config: The Config instance
    - session_manager: The SessionManager instance
    - active_persona: The currently active persona object
    - status: A dict for tracking state
    - initialize(persona_name): Method to load/switch personas
    """

    def __init__(self, config, model_pool, session_manager):
        self.config = config
        self.model_pool = model_pool
        self.session_manager = session_manager
        self.active_persona = None
        self.status = {
            "initialized": False,
            "last_response": None,
            "current_persona": "prime",
        }
        self._persona_manager = model_pool.persona_manager

    def initialize(self, persona_name: str = "prime"):
        """Load and activate a persona by name."""
        try:
            persona_data = self._persona_manager.get_persona(persona_name)
            if persona_data:
                # PersonaManager returns a dict, wrap it in MinimalPersona
                self.active_persona = MinimalPersona(persona_name, persona_data)
                self.status["current_persona"] = persona_name
                self.status["initialized"] = True
                logger.info(f"AIManagerShim: Initialized with persona '{persona_name}'")
            else:
                # Fallback to a minimal persona object
                logger.warning(f"AIManagerShim: Persona '{persona_name}' not found, using minimal fallback")
                self.active_persona = MinimalPersona(persona_name)
                self.status["current_persona"] = persona_name
                self.status["initialized"] = True
        except Exception as e:
            logger.error(f"AIManagerShim: Failed to initialize persona '{persona_name}': {e}")
            self.active_persona = MinimalPersona(persona_name)
            self.status["initialized"] = True


class MinimalPersona:
    """Minimal persona object when full persona loading fails or from dict data."""
    def __init__(self, name: str, data: Dict[str, Any] = None):
        self.name = name
        if data and isinstance(data, dict):
            # Extract traits from persona data dict
            self.traits = data.get("traits", {})
            if not self.traits:
                # Try alternate structures
                self.traits = {
                    "tone": data.get("tone", "helpful and articulate"),
                    "style": data.get("style", "conversational"),
                }
            # Copy other common persona attributes
            self.identity = data.get("identity", name)
            self.description = data.get("description", "")
            self.system_prompt = data.get("system_prompt", "")
        else:
            self.traits = {
                "tone": "helpful and articulate",
                "style": "conversational",
            }
            self.identity = name
            self.description = ""
            self.system_prompt = ""


def _pending_recital(reply: str) -> bool:
    """A recital's words come from the palace: nothing to second-guess."""
    return reply.lstrip().startswith("Here is **")


def _sources_for_observer(packet_dict, tool_texts: list) -> str:
    """What this turn was given to answer from: tool results and grounding."""
    parts = [t for t in tool_texts if t]
    try:
        for df in ((packet_dict or {}).get("content") or {}).get("data_fields") or []:
            if df.get("key") in ("tool_result", "web_grounding"):
                parts.append(json.dumps(df.get("value"), default=str, ensure_ascii=False)[:3000])
    except Exception:
        logger.debug("observer context failed (non-fatal)", exc_info=True)
    return "\n".join(parts)[:6000]


def _self_facts_for_observer(history: list, reply: str = "", session_id: str = "") -> str:
    """What is true of her and of this conversation: a reply can use these
    without anyone having to look them up."""
    from datetime import datetime, timezone
    # x9sw: the clock first, in UTC too as her prompt gives it. Last in line, it
    # was cut off by the cap, and a reply that read out the time was doubted.
    parts = ["GAIA, created by Azrael.", datetime.now(timezone.utc).strftime("UTC: %Y-%m-%d %H:%M")]
    try:
        from gaia_common.utils.world_state import format_world_state_snapshot
        parts.append(format_world_state_snapshot(max_lines=4))
        from gaia_common.utils.locality import locality_snapshot
        parts.append(json.dumps(locality_snapshot(), default=str))
        from gaia_common.utils.locality import place_names
        parts.append(place_names())
        from gaia_common.utils.host_facts import host_facts_text
        parts.append(host_facts_text())
        from gaia_common.utils.self_model import lineage_of, minds
        # She's told where her weights came from, so saying it isn't unbacked.
        parts.extend(lineage_of(m.get("weights", "")).get("history", "") for m in minds().values())
    except Exception:
        logger.debug("observer self-facts failed (non-fatal)", exc_info=True)
    # What was just said is what a reply leans on: the latest of it is kept
    # whole, and the facts get the rest of the cap.
    # The reply under check isn't evidence for itself. It's in the history by now
    # (agent_core adds it), and so it backed every name it had (x9sw).
    said = (reply or "").strip()
    earlier = [m for m in (history or []) if isinstance(m, dict)
               and not (said and m.get("role") == "assistant" and str(m.get("content", "")).strip() in (said, said.split("\n\n", 1)[-1]))]
    talk = "\n".join(str(m.get("content", ""))[:400] for m in earlier[-6:])[-1500:]
    # yj81.1: what they told her further back that the reply leans on.
    told = ""
    if said:
        try:
            from gaia_core.cognition import this_conversation as tc
            told = tc.said_earlier(session_id, said, earlier[:-6])
        except Exception:
            logger.debug("observer said-earlier failed (non-fatal)", exc_info=True)
    facts = "\n".join(p for p in parts if p)
    # After the facts (x9sw: the clock mustn't fall past the cap); the cap
    # grows by what said_earlier may add.
    return "\n".join(x for x in (talk, facts) if x).strip()[:3000] + (f"\n{told}" if told else "")


_SECOND_MIND_SECONDS = 20.0
# How long a turn waits for the engine to come back (a gear shift, ~45 s).
_ENGINE_WAIT_S = 120.0


def _packet_source(packet_data: dict) -> str:
    """Where a packet came from, as _run_loop_inner reads it: web unless it says."""
    routing = ((packet_data or {}).get("header") or {}).get("output_routing") or {}
    return routing.get("source_destination") or "web"


def _wake_for_turn(lifecycle_client, orchestrator_url, source: str) -> bool:
    """Someone spoke while she is parked: bring up the mind on the GPU before
    answering. Parked, Core answered on the CPU from its short prompt and nothing
    woke her ("capital of Australia" got "Can you check the weather forecast?",
    2026-11-04). If the wake fails the turn goes on with what is there."""
    if source not in ("web", "discord", "cli") or not lifecycle_client or not orchestrator_url:
        return False
    try:
        state = lifecycle_client.get_state_sync(timeout=3.0).state
        if getattr(state, "value", str(state)).lower() != "parked":
            return False
        from gaia_core.cognition import transmission as _tx
        _hold = _tx.held()
        if _hold:
            # parked on purpose: she answers from the CPU and stays parked
            logger.info("Main: parked and held (%s); not waking", _hold.get("reason") or "no reason given")
            return False
        import httpx
        logger.info("Main: parked and spoken to; waking first")
        if os.getenv("GAIA_IS_CANDIDATE"):  # A candidate never drives the production gearbox (GAIA_IS_CANDIDATE).
            return False
        woke = httpx.post(f"{orchestrator_url}/gpu/wake", json={}, timeout=120).json()
        if woke.get("state") == "suppressed":
            # maintenance mode: someone is using the GPU. Not a gear that
            # didn't fit: don't try gear 2 instead (it loaded Prime anyway,
            # 2026-12-18). She answers from the CPU.
            logger.info("Main: wake suppressed (%s); answering from the CPU", woke.get("message") or "maintenance")
            return False
        ok = bool(woke.get("ok"))
        if "in flight" in str(woke.get("message") or ""):
            # j80s: a shift someone asked for (POST /consciousness/awake) is
            # under way and still reads parked. Reading that as "the resting
            # gear didn't fit" put her in gear 2 over it (2026-12-26). The
            # shift wakes her: wait for it, as the wake call itself would.
            logger.info("Main: %s; waiting for it", woke.get("message"))
            return _wait_unparked(lifecycle_client, timeout=float(os.getenv("WAKE_IN_FLIGHT_WAIT_S", "90")))
        # yj81.1: the wake says where it landed. Re-reading the lifecycle here
        # timed out while Prime's CPU copy was still loading behind the wake
        # (voice first), and the client's cached "parked" sent her into gear 2
        # over a gear 1 that had just come up (2027-01-01, 110 s reply).
        landed = str(woke.get("state") or "").lower()
        if ok and landed and landed != "parked":
            return True
        state = landed or getattr(lifecycle_client.get_state_sync(timeout=3.0).state, "value", "")
        if str(getattr(state, "value", state)).lower() == "parked":
            # the resting gear didn't fit (gear 1 needs ~12.8 GB); gear 2 does
            logger.info("Main: wake into the resting gear refused; waking into gear 2")
            r = httpx.post(f"{orchestrator_url}/consciousness/focusing", json={"reason": "wake for a turn"},
                           timeout=30)
            ok = r.status_code == 200
        return ok
    except Exception as e:
        logger.warning("Main: could not wake for this turn: %s", e)
        return False


def _wait_unparked(lifecycle_client, timeout: float = 90.0, every: float = 2.0) -> bool:
    """Whether she left PARKED within `timeout` seconds."""
    import time as _t
    end = _t.time() + timeout
    while _t.time() < end:
        try:
            state = lifecycle_client.get_state_sync(timeout=3.0).state
            if getattr(state, "value", str(state)).lower() != "parked":
                return True
        except Exception:
            pass
        _t.sleep(every)
    logger.info("Main: the shift in flight hadn't finished after %.0fs; answering with what is there", timeout)
    return False


def action_gap_seed(tool: str, action: str, error: str, user_input: str, session_id: str) -> Optional[str]:
    """72sk: the seed text for a call to a real tool with an action it doesn't
    have, or None if the error isn't that. Hallucinated tool names already
    seed a capability gap (vp52); this failure only corrected her. Two cases a
    reviewer would treat differently: another tool has the action (the name
    misled her: a catalog or naming fix), or none does (an action to add)."""
    if "Unknown action" not in (error or ""):
        return None
    from datetime import datetime, timezone
    from gaia_common.utils.domain_tools import domains_with_action
    elsewhere = [d for d in domains_with_action(action) if d != tool]
    kind = "misleading_name" if elsewhere else "missing_action"
    payload = {
        "attempted_tool_name": tool, "attempted_tool_action": action, "kind": kind,
        "action_found_in": elsewhere, "error": (error or "")[:300],
        "user_request": user_input, "session_id": session_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    why = (f"'{action}' belongs to {', '.join(elsewhere)}, so the name '{tool}' misled her"
           if elsewhere else f"'{tool}' has no action '{action}' and nothing else does")
    return ("THOUGHT_SEED: capability gap — wrong action on a real tool. "
            f"{why}; this could be researched as a naming or capability fix (knowledge gap). "
            f"Payload: {json.dumps(payload, default=str)}")


async def _engine_health() -> dict:
    import httpx
    async with httpx.AsyncClient(timeout=3) as hc:
        return (await hc.get("http://localhost:8092/health")).json()


async def wait_for_engine(health=_engine_health, wait_s: float = None, sleep=asyncio.sleep, clock=None):
    """While the engine loads (a gear shift, ~45 s), status lines to yield;
    ends with True when it is up, False after `wait_s`."""
    import time
    clock = clock or time.monotonic
    wait_s = _ENGINE_WAIT_S if wait_s is None else wait_s
    t0, last = clock(), -10.0
    while clock() - t0 < wait_s:
        try:
            h = await health()
            if h.get("model_loaded") or h.get("status") == "ok":
                yield True
                return
        except Exception:
            pass
        waited = clock() - t0
        if waited - last >= 10:
            last = waited
            yield json.dumps({"type": "status", "value": "waking", "waited_s": int(waited)}) + "\n"
        await sleep(2)
    yield False


def _reply_was_amended(agent_core, session_id: str) -> bool:
    """Her last message in history carries revise.py's edit note."""
    try:
        for m in reversed(agent_core.session_manager.get_history(session_id) or []):
            if m.get("role") == "assistant":
                return "*(Edited:" in (m.get("content") or "")
    except Exception:
        logger.debug("Second mind: history read failed", exc_info=True)
    return False


def _second_mind_followup(agent_core, question: str, reply: str, known: str, session_id: str,
                          ran_tool: bool, had_source: bool) -> str:
    """Hand a reply to whichever mind isn't generating. Returns its follow-up,
    if it seems necessary. Runs after the turn, off the event loop."""
    from gaia_core.cognition.second_mind import review
    observer = "core" if agent_core._is_prime_available else "prime"
    model = agent_core.model_pool.models.get(observer)
    if model is None:
        return ""

    def generate(prompt: str) -> str:
        # x9sw: thinking off. With it on, Core spent all 70 tokens thinking and
        # answered "", and an empty answer backs nothing, so every name was doubted.
        out = model.create_chat_completion(
            messages=[{"role": "user", "content": prompt}], max_tokens=70, temperature=0.0,
            chat_template_kwargs={"enable_thinking": False})
        return out["choices"][0]["message"].get("content") or ""

    # jtwf: a check after the turn is background work. With the observer in
    # standby (503) it asked the orchestrator to wake Prime and retried three
    # times; now it fails fast and the check is skipped, never doubted.
    from gaia_core.models.vllm_remote_model import no_wake
    with no_wake():
        return review(question, reply, known, generate, observer, session_id, ran_tool, had_source)


def _this_conv_redirect(tc, session_id, user_input):
    """jqjb: this conversation's record for an inline read of her working-set file, or None."""
    try:
        from gaia_core.cognition import this_conversation as _tconv
        if not _tconv.enabled():
            return None
        return _tconv.redirect(tc.tool_name, tc.tool_action, tc.tool_params, session_id, user_input or "")
    except Exception:
        logger.debug("this-conversation redirect failed", exc_info=True)
        return None


def _this_conv_palace(tc, result, session_id, user_input, history):
    """4xw7: an inline palace recall about this conversation, answered from its record."""
    try:
        from gaia_core.cognition import this_conversation as _tconv
        if not _tconv.enabled():
            return result
        return _tconv.palace_result(tc.tool_name, tc.tool_action, tc.tool_params, result,
                                    session_id, user_input or "", history)
    except Exception:
        logger.debug("this-conversation palace check failed", exc_info=True)
        return result


def _resolve_cfr_recall(history, rid, tool_ledger=None):
    """CFR Phase 2b: resolve a BLURred turn (or tool-ledger entry) by id.

    The page-fault handler for conversation-as-virtual-memory. When GAIA emits
    an expand_context tool call to page set-aside content back, we resolve it
    locally — no MCP round-trip. Two backing stores: this session's history
    (conversation turns) and the tool ledger (full bodies of recent tool/fetch
    results, id 'tl…'). Returns a compact result dict, or None if not found.
    Pure + side-effect-free so it can be unit-tested in isolation.
    """
    if not rid:
        return None
    for m in (history or []):
        if str(m.get("id")) != str(rid):
            continue
        text = (m.get("content") or "")
        try:
            from gaia_core.utils.output_router import _strip_think_tags_robust
            text = _strip_think_tags_robust(text)
        except Exception:
            pass  # strip is best-effort; never let it drop a valid match
        return {"recalled_turn_id": str(rid), "role": m.get("role", "?"), "text": text[:2000]}
    # Fall back to the tool ledger: page the full body of a recent tool result.
    for e in (tool_ledger or []):
        if str(e.get("id")) == str(rid):
            _body = e.get("body") or e.get("gist") or ""
            _prov = e.get("title") or e.get("url") or e.get("tool", "")
            return {"recalled_turn_id": str(rid), "role": "tool",
                    "text": (f"{_prov}\n{_body}" if _prov else _body)[:6000]}
    return None


def initialize_cognitive_system():
    """
    Initialize the cognitive system components.
    Called during FastAPI startup.
    """
    global _agent_core, _ai_manager

    logger.info("Initializing GAIA cognitive system...")

    try:
        # Import components
        from gaia_core.config import get_config
        from gaia_core.models.model_pool import get_model_pool
        from gaia_core.memory.session_manager import SessionManager
        from gaia_core.cognition.agent_core import AgentCore

        # Get config and model pool
        config = get_config()
        model_pool = get_model_pool()

        # Check if models should be auto-loaded
        from gaia_common.utils.flag_defaults import autoload_models
        autoload = autoload_models()
        allow_prime = os.getenv("GAIA_ALLOW_PRIME_LOAD", "0") == "1"

        if autoload:
            logger.info("GAIA_AUTOLOAD_MODELS=1: Loading models on startup...")
            if allow_prime:
                model_pool.enable_prime_load()
            model_pool.load_models()
        else:
            logger.info("GAIA_AUTOLOAD_MODELS=0: Models will load on first use (lazy loading)")
            # Ensure prime load is allowed for lazy loading
            if allow_prime:
                model_pool.enable_prime_load()

        # Initialize session manager
        session_manager = SessionManager(config)

        # Create the AIManager shim
        _ai_manager = AIManagerShim(config, model_pool, session_manager)
        _ai_manager.initialize("prime")

        # Create the AgentCore
        _agent_core = AgentCore(_ai_manager)

        # ── Auto-register default LoRA adapter with vLLM if it exists on disk ──
        try:
            from pathlib import Path
            adapter_name = "gaia_persona_v1"
            adapter_path = Path("/models/lora_adapters/tier1_global") / adapter_name
            if (adapter_path / "adapter_config.json").exists():
                registered = model_pool.register_adapter_with_prime(
                    adapter_name, str(adapter_path),
                )
                if registered:
                    logger.info("Default persona adapter '%s' registered with Prime", adapter_name)
                else:
                    logger.warning("Could not register default persona adapter '%s'", adapter_name)
            else:
                logger.info("No persona adapter at %s — running without LoRA", adapter_path)
        except Exception:
            logger.debug("Adapter auto-registration skipped", exc_info=True)

        # ── Start Heartbeat Time Check ──
        try:
            from gaia_common.utils.heartbeat_time_check import start_heartbeat
            heartbeat_interval = int(os.getenv("HEARTBEAT_INTERVAL_SECONDS", "300"))
            start_heartbeat(interval_seconds=heartbeat_interval)
            logger.info("Heartbeat time check started (interval=%ds)", heartbeat_interval)
        except Exception:
            logger.debug("Heartbeat time check not started", exc_info=True)

        logger.info("GAIA cognitive system initialized successfully")
        return True

    except Exception as e:
        log_gaia_error(logger, "GAIA-CORE-003", str(e), exc_info=True)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    success = initialize_cognitive_system()
    if not success:
        log_gaia_error(logger, "GAIA-CORE-003", "Endpoints will return errors")

    # Fetch critical instances for app.state
    from gaia_core.config import get_config
    from gaia_core.models.model_pool import get_model_pool
    
    config = get_config()
    pool = get_model_pool()

    # Store critical instances on app.state for endpoint access
    app.state.config = config
    app.state.model_pool = pool

    # h3ds: pre-warm the embed-intent classifier at startup instead of
    # leaving it to lazy-init on first use. EmbedIntentClassifier.instance()
    # is a process-wide singleton whose .ready flag only flips True inside
    # agent_core.py's run_turn() generator body — but generators don't run
    # any code until first iterated, and main.py's own tool-suppression gate
    # (further down in this file) checks `.ready` SYNCHRONOUSLY, right after
    # creating that generator, before the first token is ever pulled from
    # it. On the very first turn any freshly-started gaia-core process
    # handles, that check sees `.ready == False` and silently skips
    # suppression for that one turn — Core gets primed by prompt_builder.py
    # (which reads the intent agent_core's generator body classifies a few
    # lines into its own execution) into a tool-free "social mode" prompt,
    # but main.py's gate never got the memo and lets a hallucinated tool
    # call through to a real (doomed) MCP round-trip, leaking the raw
    # "[calling...]"/"[...-> failed]" markers. Every later turn in the same
    # process works fine because the singleton is already initialised by
    # then. Doing it here, once, before the app starts accepting traffic,
    # removes the race instead of papering over one specific turn.
    try:
        from gaia_core.cognition.nlu.embed_intent_classifier import EmbedIntentClassifier
        _embed_intent_cfg = getattr(config, 'constants', {}).get("EMBED_INTENT", {}) or {}
        if _embed_intent_cfg.get("enabled", True):
            _eic_startup = EmbedIntentClassifier.instance()
            if not _eic_startup.ready:
                _embed_model_startup = pool.get_embed_model(timeout=0, lazy_load=True)
                if _embed_model_startup is not None:
                    _eic_startup.initialise(_embed_model_startup, config=_embed_intent_cfg)
                    logger.info("EmbedIntentClassifier pre-warmed at startup (ready=%s)", _eic_startup.ready)
                else:
                    logger.warning("EmbedIntentClassifier pre-warm skipped: embed model unavailable at startup")
    except Exception:
        logger.warning("EmbedIntentClassifier pre-warm failed (non-fatal, will lazy-init on first turn)", exc_info=True)

    # rdq1.7: the campaign's name hashes (a ~20 s Kanka fetch through gaia-mcp)
    # load in the background now, so no turn waits for them.
    try:
        from gaia_core.cognition import campaign_scope
        campaign_scope.refresh()
    except Exception:
        logger.warning("Campaign name warm-up failed (non-fatal)", exc_info=True)

    # Start sleep cycle loop
    _sleep_loop = None
    try:
        from gaia_core.cognition.sleep_cycle_loop import SleepCycleLoop
        sleep_enabled = getattr(config, "SLEEP_ENABLED", True)
        if sleep_enabled:
            # Pass turn semaphore and event loop for Initiative Bridge (Phase 6)
            try:
                _loop = asyncio.get_running_loop()
            except RuntimeError:
                _loop = None
            _sleep_loop = SleepCycleLoop(
                config,
                model_pool=_ai_manager.model_pool if _ai_manager else None,
                agent_core=_agent_core,
                session_manager=_ai_manager.session_manager if _ai_manager else None,
                turn_semaphore=_turn_semaphore,
                event_loop=_loop,
            )
            # Store sleep-specific instances on app.state
            app.state.sleep_wake_manager = _sleep_loop.sleep_wake_manager
            app.state.idle_monitor = _sleep_loop.idle_monitor
            app.state.sleep_cycle_loop = _sleep_loop
            app.state.timeline_store = _sleep_loop.timeline_store
            app.state.heartbeat = _sleep_loop.heartbeat
            app.state.temporal_state_manager = (
                _sleep_loop.heartbeat._temporal_state_manager
                if _sleep_loop.heartbeat else None
            )

            # Lifecycle client — queries the orchestrator's unified state machine
            try:
                from gaia_common.lifecycle.client import LifecycleClient
                _orchestrator_url = os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")
                app.state.lifecycle_client = LifecycleClient(_orchestrator_url)
                logger.info("Lifecycle client initialized (orchestrator: %s)", _orchestrator_url)
            except ImportError:
                app.state.lifecycle_client = None
                logger.debug("Lifecycle client not available")

            # Wire timeline store and lifecycle client to agent_core
            if _agent_core is not None:
                _agent_core.timeline_store = _sleep_loop.timeline_store
                _agent_core._lifecycle_client = app.state.lifecycle_client

            # Synchronize initial SleepWakeManager state with orchestrator lifecycle
            if app.state.lifecycle_client and app.state.sleep_wake_manager:
                try:
                    logger.info("Synchronizing initial sleep-wake state with orchestrator...")
                    snapshot = app.state.lifecycle_client.get_state_sync(timeout=3.0)
                    from gaia_core.cognition.sleep_wake_manager import GaiaState
                    state_val = snapshot.state
                    logger.info("Orchestrator lifecycle state on boot: %s", state_val)
                    if state_val in ("sleep", "deep_sleep", "parked"):
                        app.state.sleep_wake_manager.state = GaiaState.ASLEEP
                        logger.info("Synced local SleepWakeManager to ASLEEP")
                    elif state_val == "meditation":
                        app.state.sleep_wake_manager.state = GaiaState.DREAMING
                        logger.info("Synced local SleepWakeManager to DREAMING")
                    elif state_val in ("awake", "listening", "focusing"):
                        app.state.sleep_wake_manager.state = GaiaState.ACTIVE
                        logger.info("Synced local SleepWakeManager to ACTIVE")
                except Exception as sync_exc:
                    logger.warning("Failed to sync initial sleep-wake state with orchestrator: %s", sync_exc)

            _sleep_loop.start()
            logger.info("Sleep cycle loop started")
        else:
            logger.info("Sleep cycle disabled (SLEEP_ENABLED=False)")
    except Exception:
        logger.warning("Failed to start sleep cycle loop", exc_info=True)

    # Start idle heartbeat — the "sound of silence"
    _idle_heartbeat = None
    if getattr(config, "HEARTBEAT_ENABLED", True):
        try:
            from gaia_core.cognition.idle_heartbeat import IdleHeartbeat
            _idle_heartbeat = IdleHeartbeat(
                config=config,
                model_pool=pool,
                timeline_store=getattr(app.state, "timeline_store", None),
                session_manager=getattr(_agent_core, "session_manager", None) if _agent_core else None,
                sleep_wake_manager=getattr(app.state, "sleep_wake_manager", None),
            )
            _idle_heartbeat.start()
            app.state.idle_heartbeat = _idle_heartbeat
            logger.info("Idle heartbeat started")
        except Exception:
            logger.warning("Failed to start idle heartbeat", exc_info=True)
    else:
        logger.info("Idle heartbeat disabled (HEARTBEAT_ENABLED=False)")

    # (rdq1, 2026-12-01: the KV cache manager is retired. It saved and
    # restored llama-server slots; neither engine has the slot API, so in
    # its 2,107 checkpoints it never saved, restored or compacted anything.
    # gaia_cpp reuses KV in-process.)

    # Start audio commentary daemon
    _audio_commentary = None
    if getattr(config, "HEARTBEAT_ENABLED", True):
        try:
            from gaia_core.cognition.audio_commentary import AudioCommentaryEvaluator
            from gaia_core.config import get_config as _get_config_ac

            _ac_config = _get_config_ac()
            _audio_commentary = AudioCommentaryEvaluator(
                model_pool=_ai_manager.model_pool if _ai_manager else None,
                agent_core=_agent_core,
                sleep_wake_manager=getattr(app.state, "sleep_wake_manager", None),
                config=_ac_config,
            )
            _audio_commentary.start()
            app.state.audio_commentary = _audio_commentary
        except Exception:
            logger.warning("Failed to start audio commentary daemon", exc_info=True)
    else:
        logger.info("Audio commentary daemon disabled (HEARTBEAT_ENABLED=False)")

    yield

    # Shutdown — write cognitive checkpoints before stopping
    logger.info("GAIA Core shutting down — writing cognitive checkpoints...")
    try:
        _write_shutdown_checkpoints(app)
    except Exception:
        logger.warning("Shutdown checkpoint write failed", exc_info=True)

    # gqqd: the embedded engine is a child process the container's stop
    # signal never reaches (uvicorn is PID 1), so it was killed without
    # saving. Unloading it here saves Core's KV and context for next start.
    try:
        import httpx
        _url = os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092").rstrip("/")
        _r = httpx.post(f"{_url}/model/unload", timeout=30.0)
        logger.info("Engine unloaded for shutdown (continuity saved): HTTP %s", _r.status_code)
    except Exception:
        logger.warning("Engine unload on shutdown failed", exc_info=True)

    if _audio_commentary is not None:
        _audio_commentary.stop()
        logger.info("Audio commentary daemon stopped")

    if _sleep_loop is not None:
        _sleep_loop.initiate_shutdown()
        logger.info("Sleep cycle loop stopped (OFFLINE)")
    logger.info("GAIA Core shutdown complete.")


def _write_shutdown_checkpoints(app: FastAPI) -> dict:
    """Write prime.md and Core.md checkpoints (called on shutdown and via endpoint)."""
    results: Dict[str, Dict[str, Any]] = {}

    if _ai_manager is None:
        logger.warning("Cannot write checkpoints — cognitive system not initialized")
        return {"error": "cognitive system not initialized"}

    config = _ai_manager.config
    model_pool = _ai_manager.model_pool
    timeline_store = getattr(app.state, "timeline_store", None)
    sleep_wake_manager = getattr(app.state, "sleep_wake_manager", None)

    # Write prime.md
    try:
        from gaia_core.cognition.prime_checkpoint import PrimeCheckpointManager

        pm = PrimeCheckpointManager(config, timeline_store=timeline_store)
        pm.rotate_checkpoints()
        path = pm.create_checkpoint(packet=None, model_pool=model_pool)
        # 02m5: a restart is not sleep. Left unconsumed, this "preparing for a
        # sleep cycle" note went into every non-trivial prompt until a real
        # wake, which a plain restart never has (Prime dropped URLs under it).
        # Here, not after the writes: Core.md can outlast the stop grace period.
        pm.mark_consumed()
        results["prime"] = {"status": "ok", "path": str(path)}
        logger.info("Shutdown checkpoint: prime.md written")
    except Exception as exc:
        results["prime"] = {"status": "error", "detail": str(exc)}
        logger.error("Shutdown checkpoint: prime.md failed: %s", exc, exc_info=True)

    # Write Core.md (formerly Lite.md)
    try:
        from gaia_core.cognition.lite_journal import LiteJournal

        lj = LiteJournal(
            config,
            model_pool=model_pool,
            timeline_store=timeline_store,
            sleep_wake_manager=sleep_wake_manager,
        )
        entry = lj.write_entry()
        if entry:
            results["core"] = {"status": "ok", "chars": len(entry)}
            logger.info("Shutdown checkpoint: Core.md entry written")
        else:
            results["core"] = {"status": "skipped", "reason": "no Core model available"}
            logger.info("Shutdown checkpoint: Core.md skipped (no model)")
    except Exception as exc:
        results["core"] = {"status": "error", "detail": str(exc)}
        logger.error("Shutdown checkpoint: Core.md failed: %s", exc, exc_info=True)

    return results


app = FastAPI(
    title="GAIA Core",
    description="The Brain - Cognitive loop and reasoning engine",
    version="0.1.0",
    lifespan=lifespan,
)

# Inter-service HMAC authentication
try:
    from gaia_common.utils.service_auth import AuthMiddleware
    if AuthMiddleware:
        app.add_middleware(AuthMiddleware, service="gaia-core")
    # Every call from this process to a gaia-* host carries a signature.
    from gaia_common.utils.service_auth import install_outbound_signing
    install_outbound_signing()
except ImportError:
    pass

# Host header allowlist, outermost (TRUSTED_HOST_MODE=log|enforce).
try:
    from gaia_common.utils.trusted_host import install as _install_trusted_host
    _install_trusted_host(app, "gaia-core")
except ImportError:
    pass

# Register GPU management endpoints (used by orchestrator for sleep/wake handoff)
from gaia_core.api.gpu_endpoints import router as gpu_router
app.include_router(gpu_router)

# Register sleep cycle endpoints
from gaia_core.api.sleep_endpoints import router as sleep_router
app.include_router(sleep_router)

# Register model/adapter management endpoints (adapter notifications from gaia-study)
from gaia_core.api.model_endpoints import router as model_router
app.include_router(model_router)


@app.post("/api/repair/structural")
async def repair_structural_error(request: Request):
    """
    Cognitive repair endpoint for structural code errors.
    Expects JSON: { "service": "...", "broken_code": "...", "error_msg": "...", "file_path": "..." }
    If file_path is provided, gaia-core validates and writes the fix directly (avoids ro-mount
    issues in the caller). Returns { "status": "repaired", "file_path": "..." } on success.
    If file_path is omitted, returns { "fixed_code": "..." } for the caller to handle.
    """
    import ast as _ast
    from pathlib import Path as _Path

    data = await request.json()
    service = data.get("service", "unknown")
    broken_code = data.get("broken_code")
    error_msg = data.get("error_msg")
    file_path = data.get("file_path")  # optional: let gaia-core write the fix

    if not broken_code or not error_msg:
        return JSONResponse(status_code=400, content={"error": "Missing broken_code or error_msg"})

    try:
        from gaia_core.cognition.structural_surgeon import StructuralSurgeon
        surgeon = StructuralSurgeon(request.app.state.config, request.app.state.model_pool)
        fixed_code = surgeon.repair_structural_failure(service, broken_code, error_msg)

        if not fixed_code:
            return JSONResponse(status_code=500, content={"error": "HA surgery failed to generate fix"})

        if file_path:
            # Validate then write — gaia-core has rw access to the project root
            try:
                _ast.parse(fixed_code)
            except SyntaxError as e:
                return JSONResponse(status_code=422, content={"error": f"Fix failed validation: {e}"})
            target = _Path(file_path)
            target.write_text(fixed_code)
            logger.info("Structural repair: wrote fix to %s", file_path)
            return {"status": "repaired", "file_path": file_path}

        return {"fixed_code": fixed_code}
    except Exception as e:
        logger.exception("Structural repair API failed")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/api/doctor/diagnose")
async def doctor_diagnose(request: Request):
    """
    Doctor-initiated diagnostic turn.
    Triggered when a reload loop or resource spike is detected.
    """
    data = await request.json()
    service = data.get("service")
    logs = data.get("logs")
    
    if not service or not logs:
        return JSONResponse(status_code=400, content={"error": "Missing service or logs"})
        
    log_gaia_error(logger, "GAIA-CORE-002", f"Doctor-initiated diagnosis: {service} is in a restart loop")
    
    # Create a specialized internal packet for self-healing
    
    diagnostics_prompt = (
        f"URGENT SYSTEM REPAIR: The service '{service}' is caught in a recursive restart loop. "
        f"Analyze the following logs and determine the root cause. If it is a recursive file write "
        f"(feedback loop), propose a fix to exclude the path or change the logic. "
        f"RECENT LOGS:\n{logs}"
    )
    
    # This turn will be processed with high-reasoning priority
    import time
    return StreamingResponse(
        _agent_core.run_turn(
            user_input=diagnostics_prompt,
            session_id=f"diagnostics_{service}_{int(time.time())}",
            source="gaia-doctor"
        ),
        media_type="application/x-ndjson"
    )

@app.post("/api/doctor/review")
async def doctor_review(request: Request):
    """
    Cognitive veto point for sovereign promotion.
    Doctor submits candidate→production diffs; GAIA (Prime) reviews and approves/denies.
    Expects JSON: { "diffs": [...], "source": "doctor_sovereign_promote", "file_count": N }
    Returns: { "approved": true/false, "reason": "..." }
    """
    data = await request.json()
    diffs = data.get("diffs", [])
    source = data.get("source", "unknown")

    if not diffs:
        return JSONResponse(status_code=400, content={"error": "No diffs provided"})

    logger.info("🔱 SOVEREIGN REVIEW: %d files from %s", len(diffs), source)

    # Build a review prompt for GAIA Prime
    diff_summary = []
    for d in diffs[:10]:  # Cap at 10 files to stay within context
        vital_tag = " [VITAL ORGAN]" if d.get("vital") else ""
        diff_summary.append(f"### {d['file']}{vital_tag}\n```diff\n{d['diff'][:4000]}\n```")

    review_prompt = (
        "SOVEREIGN PROMOTION REVIEW\n\n"
        "The Doctor has detected that candidate files differ from production. "
        "Review the following diffs and determine if they should be promoted.\n\n"
        "Approve ONLY if:\n"
        "- Changes are syntactically valid\n"
        "- No obvious regressions or security issues\n"
        "- Changes appear intentional (not corruption)\n\n"
        "Respond with EXACTLY one line:\n"
        "APPROVED: <brief reason>\n"
        "or\n"
        "DENIED: <brief reason>\n\n"
        + "\n\n".join(diff_summary)
    )

    try:
        # Use the agent core for cognitive review
        response_text = ""
        for chunk in _agent_core.run_turn(
            user_input=review_prompt,
            session_id=f"sovereign_review_{int(_time.time())}",
            source="gaia-doctor",
        ):
            if chunk.get("type") == "token":
                response_text += chunk.get("value", "")

        # Parse the response
        response_upper = response_text.upper()
        if "APPROVED" in response_upper:
            reason = response_text.strip().split(":", 1)[-1].strip() if ":" in response_text else "Approved by GAIA"
            logger.info("🔱 SOVEREIGN REVIEW: APPROVED — %s", reason[:200])
            return {"approved": True, "reason": reason[:500]}
        else:
            reason = response_text.strip().split(":", 1)[-1].strip() if ":" in response_text else "Denied by GAIA"
            logger.warning("🔱 SOVEREIGN REVIEW: DENIED — %s", reason[:200])
            return {"approved": False, "reason": reason[:500]}

    except Exception as e:
        logger.exception("Sovereign review failed")
        return JSONResponse(status_code=500, content={"approved": False, "reason": str(e)})


_core_boot_time = __import__("time").monotonic()
_STARTUP_GRACE_SECONDS = 90  # Engine model load takes ~60s after container start


@app.get("/health")
async def health_check():
    """Health check endpoint for container orchestration.

    Returns 200 with inference_ok=true if the Core inference backend
    is reachable, or 200 with status=healthy during the startup grace
    period while models are still loading (not degraded — loading is
    expected, not broken).  After the grace window, reports degraded
    if inference is unreachable so Doctor can remediate.
    """
    import os, time as _t
    core_endpoint = os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092")
    inference_ok = False
    inference_detail = ""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{core_endpoint}/health")
            inference_ok = resp.status_code == 200
            if not inference_ok:
                inference_detail = f"status={resp.status_code}"
            else:
                try:
                    _engine_health = resp.json()
                except Exception:
                    _engine_health = {}
                # 29yq: the engine's drain flag 503s ALL inference while
                # /health stays 200 — a stale drain (never resumed) left the
                # pipeline dead-but-"healthy" for days and the doctor never
                # remediated. A drain is legitimate for the seconds of a gear
                # shift; the doctor's failure threshold + confirmation
                # re-check absorb that. One that persists across polls is
                # stale and MUST surface as degraded.
                if _engine_health.get("draining"):
                    inference_ok = False
                    inference_detail = "engine draining (503s all inference; stale if persistent)"
                # t0f2: the embedded engine's own /health now probes CUDA
                # when it expects to be on GPU (see gaia-engine manager.py
                # health_response()) — a stale driver context after a host
                # reboot used to report "healthy" right up until a real
                # request crashed. Surface that here the same way draining
                # is surfaced, so Doctor's existing degraded-status
                # remediation picks it up with no Doctor-side changes.
                if _engine_health.get("cuda_healthy") is False:
                    inference_ok = False
                    inference_detail = f"embedded engine: {_engine_health.get('cuda_detail', 'CUDA unhealthy')}"
    except Exception as _inf_exc:
        inference_detail = str(_inf_exc)[:100]

    in_grace = (_t.monotonic() - _core_boot_time) < _STARTUP_GRACE_SECONDS

    if inference_ok:
        status = "healthy"
    elif in_grace:
        status = "healthy"  # Still loading — don't trigger remediation
        inference_detail = inference_detail or "engine loading (startup grace)"
    else:
        status = "degraded"

    # Observer (conscience) health — A3. Surfaces a silently-degraded gate-2
    # (the observer soft-fails to OK) so Doctor, which polls /health, can see it.
    # A failing conscience degrades the service even if inference is fine.
    try:
        from gaia_core.utils.stream_observer import observer_health
        _obs = observer_health()
        if _obs and not _obs.get("healthy", True):
            if status == "healthy":
                status = "degraded"
            inference_detail = (inference_detail or "ok") + " | observer degraded (conscience failing)"
    except Exception:
        _obs = None

    return JSONResponse(
        status_code=200,
        content={
            "status": status,
            "service": "gaia-core",
            "inference_ok": inference_ok,
            "inference_detail": inference_detail or "ok",
            "observer": _obs,
            "transmission": _transmission_status(),
        }
    )


def _transmission_status() -> dict:
    try:
        from gaia_core.cognition import transmission
        return transmission.status()
    except Exception as e:
        return {"error": str(e)[:120]}


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "gaia-core",
        "description": "GAIA Cognitive Loop Service",
        "endpoints": {
            "/health": "Health check",
            "/": "This endpoint",
            "/process_packet": "Process a CognitionPacket through the cognitive loop",
            "/status": "Get cognitive system status",
            "/gpu/status": "GPU state (active/sleeping)",
            "/gpu/release": "Put gaia-prime to sleep, free GPU",
            "/gpu/reclaim": "Wake gaia-prime, restore GPU inference",
            "/sleep/status": "Sleep cycle state machine status",
            "/sleep/wake": "Send wake signal (POST)",
            "/sleep/study-handoff": "Study handoff notification (POST)",
            "/sleep/distracted-check": "Check for canned response (GET)",
            "/sleep/shutdown": "Graceful shutdown (POST)",
            "/cognition/checkpoint": "Write cognitive checkpoints (POST)",
            "/api/sessions": "List all sessions (GET) / Create session (POST)",
            "/api/sessions/{id}/history": "Get session message history (GET)",
            "/api/sessions/{id}/summary": "Generate session summary (POST)",
            "/api/sessions/{id}/meta": "Update session metadata (PUT)",
        }
    }


@app.get("/status")
async def get_status():
    """Get the status of the cognitive system."""
    global _agent_core, _ai_manager

    if _agent_core is None or _ai_manager is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_initialized",
                "service": "gaia-core",
                "message": "Cognitive system not initialized",
            }
        )

    # Get model pool status
    model_pool = _ai_manager.model_pool
    available_models = list(model_pool.models.keys()) if hasattr(model_pool, 'models') else []
    model_status = getattr(model_pool, 'model_status', {})

    return {
        "status": "operational",
        "service": "gaia-core",
        "ai_manager": {
            "initialized": _ai_manager.status.get("initialized", False),
            "current_persona": _ai_manager.status.get("current_persona"),
        },
        "models": {
            "available": available_models,
            "status": model_status,
        }
    }


@app.post("/drills/archive")
async def drills_archive(body: dict | None = None):
    """Move drill sessions (simon-/probe-/cogtest-) out of her session store
    into the drill archive (2nzm.4). Simon Says calls it after a run with
    {"prefix": "simon-<run>", "label": "<run>"}; without a prefix it sweeps
    every drill session quiet for `idle_s` (default 600)."""
    body = body or {}
    if _agent_core is None:
        return JSONResponse(status_code=503, content={"error": "not ready"})
    from gaia_core.memory.drill_archive import archive_drill_sessions
    prefix = str(body.get("prefix") or "")
    out = await asyncio.to_thread(
        archive_drill_sessions, _agent_core.session_manager, prefix=prefix,
        label=str(body.get("label") or ""), idle_s=float(body.get("idle_s", 0 if prefix else 600)))
    return out


@app.post("/drills/review")
async def drills_review():
    """Review the newest unreviewed Simon Says run now, as a drill (2nzm.4);
    the same thing the drill_review sleep task does."""
    if _agent_core is None or getattr(_agent_core, "model_pool", None) is None:
        return JSONResponse(status_code=503, content={"error": "not ready"})
    from gaia_core.cognition import drill_review
    from gaia_core.cognition.self_review import chat_generator
    gen = chat_generator(_agent_core.model_pool, roles=("core", "prime"), max_tokens=300, temperature=0.3)
    return await asyncio.to_thread(drill_review.run, gen)


@app.post("/cognition/checkpoint")
async def cognition_checkpoint():
    """Write cognitive checkpoints (prime.md + Lite.md).

    Called by graceful_checkpoint.sh before container shutdown, or manually
    to persist cognitive state.  Safe to call multiple times.
    """
    results = _write_shutdown_checkpoints(app)

    if "error" in results:
        return JSONResponse(status_code=503, content=results)

    return JSONResponse(status_code=200, content=results)


# ── Session / Conversation Management ──────────────────────────────────────

@app.get("/api/sessions")
async def list_sessions():
    """List all sessions with metadata."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})

    sm = _ai_manager.session_manager
    sessions_out = []
    for sid, session in sm.sessions.items():
        last_ts = session.last_message_timestamp()
        sessions_out.append({
            "session_id": sid,
            "title": session.meta.get("title", sid),
            "message_count": len(session.history),
            "created_at": session.created_at.isoformat(),
            "updated_at": last_ts.isoformat() if last_ts else session.created_at.isoformat(),
        })
    # Sort by most recently updated first
    sessions_out.sort(key=lambda s: s["updated_at"], reverse=True)
    return {"sessions": sessions_out}


@app.post("/api/sessions")
async def create_session(request: Request):
    """Create a new conversation session."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})

    data = await request.json()
    session_id = data.get("session_id", f"web_{__import__('uuid').uuid4().hex[:8]}")
    title = data.get("title", "New conversation")

    sm = _ai_manager.session_manager
    session = sm.get_or_create_session(session_id)
    session.meta["title"] = title
    sm._save_state()

    return {
        "session_id": session_id,
        "title": title,
        "created_at": session.created_at.isoformat(),
    }


@app.get("/api/sessions/{session_id}/history")
async def get_session_history(session_id: str):
    """Get full message history for a session."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})

    sm = _ai_manager.session_manager
    if session_id not in sm.sessions:
        return JSONResponse(status_code=404, content={"error": f"Session '{session_id}' not found"})

    history = sm.get_history(session_id)
    session = sm.sessions[session_id]
    return {
        "session_id": session_id,
        "title": session.meta.get("title", session_id),
        "messages": history,
    }


@app.post("/api/sessions/{session_id}/summary")
async def generate_session_summary(session_id: str):
    """Generate a summary of the conversation for the context pool."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})

    sm = _ai_manager.session_manager
    if session_id not in sm.sessions:
        return JSONResponse(status_code=404, content={"error": f"Session '{session_id}' not found"})

    session = sm.sessions[session_id]
    if not session.history:
        return {"session_id": session_id, "summary": "", "keywords": []}

    try:
        summary = sm.summarizer.generate_summary(session.history, packet=None)
        keywords = sm.keyword_extractor.extract_keywords(session.history)
    except Exception as e:
        logger.warning("Summary generation failed for %s: %s", session_id, e)
        # Fallback: take first and last messages as a crude summary
        first_msg = session.history[0].get("content", "")[:200]
        last_msg = session.history[-1].get("content", "")[:200] if len(session.history) > 1 else ""
        summary = f"Conversation starting with: {first_msg}"
        if last_msg:
            summary += f" ... ending with: {last_msg}"
        keywords = []

    return {
        "session_id": session_id,
        "title": session.meta.get("title", session_id),
        "summary": summary,
        "keywords": keywords,
    }


@app.post("/api/gear/hold")
async def gear_hold(request: Request):
    """Hold a park on purpose ({"hold": true, "reason": "..."}): messages don't
    wake her and engineering turns don't shift her up. {"hold": false} lets
    her wake and shift on her own again."""
    from gaia_core.cognition import transmission as _tx
    data = await request.json()
    return _tx.set_hold(bool(data.get("hold")), data.get("reason") or "", data.get("by") or "api")


@app.post("/api/sessions/{session_id}/posted")
async def record_post(request: Request, session_id: str):
    """Something she posted on her own (discord_post), kept in that channel's
    history so she knows what she said there when someone answers it. Not an
    exchange: nobody's message prompted it."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})
    data = await request.json()
    text = (data.get("text") or "").strip()
    if not text:
        return JSONResponse(status_code=400, content={"error": "text is required"})
    _ai_manager.session_manager.add_message(
        session_id, "assistant", text, meta={"unprompted": True, "via": data.get("via") or "post"})
    return {"ok": True, "session_id": session_id}


@app.post("/api/sessions/{session_id}/heard")
async def heard_message(request: Request, session_id: str):
    """A channel message that arrived while she was asleep (hwfs): kept in
    that channel's history, by code, so her next turn there sees it ("look
    at my post"). No model call, no wake, no reply."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})
    data = await request.json()
    text = (data.get("text") or "").strip()
    if not text:
        return JSONResponse(status_code=400, content={"error": "text is required"})
    speaker = ""
    try:
        from gaia_common.utils import people as _pp
        person = _pp.note_channel_author(session_id, str(data.get("author_id") or ""),
                                         data.get("author_name") or "", speaking=False)
        speaker = _pp._main_name(person) if person else ""
    except Exception:
        logger.debug("heard: speaker unknown", exc_info=True)
    speaker = speaker or (data.get("author_name") or "").strip()
    _ai_manager.session_manager.add_message(
        session_id, "user", text, meta={"heard": data.get("state") or "asleep"}, speaker=speaker or None)
    logger.info("session=%s: kept a message heard while %s", session_id, data.get("state") or "asleep")
    return {"ok": True, "session_id": session_id}


@app.post("/api/sessions/{session_id}/revise")
async def revise_message(request: Request, session_id: str):
    """Edit a message she already sent (revise.py): minor in place, major with
    a note saying what changed; her history keeps the new text."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})
    data = await request.json()
    from gaia_core.cognition.revise import revise
    loop = asyncio.get_running_loop()
    try:
        final = await loop.run_in_executor(None, lambda: revise(
            _ai_manager.session_manager, session_id, data.get("containing") or "", data.get("text") or "",
            data.get("reason") or "", major=bool(data.get("major")), note=data.get("note") or ""))
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    return {"revised": final is not None, "text": final}


@app.post("/api/sessions/{session_id}/abort")
async def abort_turn(session_id: str, request: Request):
    """Stop her reply on this session (!abort, or a stop button): its running
    generations end with what they have and the rest of the turn starts none.
    Body: {"requester": {"source", "user_id"}} from the transport; only the
    person whose turn it is, or the operator, may stop it (stop_turn.may_stop).
    Other sessions' replies go on (yj81.1)."""
    from gaia_core.cognition.stop_turn import may_stop, stop
    try:
        body = await request.json()
    except Exception:
        body = {}
    ok, why = may_stop(session_id, (body or {}).get("requester") or {})
    if not ok:
        logger.info("Stop refused for %s: %s", session_id, why)
        return JSONResponse(status_code=403, content={"ok": False, "error": why})
    return await asyncio.to_thread(stop, session_id, bool(_TURNS_IN_FLIGHT.get(session_id)))


@app.post("/api/sessions/{session_id}/missed")
async def missed_message(session_id: str, owed_only: bool = False):
    """After a quiet spell in a channel: the message since her last reply she
    should have answered, if any (missed_sweep). Each is looked at once.
    First, what she said she'd do and didn't (owed_actions); owed_only=1
    looks at that alone (gaia-web, once after it starts)."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})
    from gaia_core.cognition.missed_sweep import pick_missed
    from gaia_core.cognition.self_review import chat_generator
    if _TURNS_IN_FLIGHT.get(session_id):
        # she's answering in this channel right now; nothing is missed yet
        logger.info("session=%s: a turn is in flight; no missed-message pick", session_id)
        return {"pick": None, "busy": True}
    history = _ai_manager.session_manager.get_history(session_id) or []
    loop = asyncio.get_running_loop()
    from gaia_core.cognition import owed_actions
    owed = await loop.run_in_executor(None, lambda: owed_actions.pick(
        _ai_manager.session_manager, session_id,
        chat_generator(_ai_manager.model_pool, max_tokens=120, temperature=0.0)))
    if owed or owed_only:
        return {"pick": owed}
    pick = await loop.run_in_executor(None, lambda: pick_missed(
        history, session_id, chat_generator(_ai_manager.model_pool, max_tokens=160, temperature=0.0)))
    if pick:
        logger.info("session=%s: a missed message to answer, from %s", session_id, pick.get("speaker") or "someone")
    elif os.environ.get("CHANNEL_REVIEW_ENABLED", "1").lower() in ("1", "true", "yes", "on"):
        # the same quiet spell: she looks back over the chat (channel_review)
        try:
            from gaia_core.cognition import channel_review, long_read
            from gaia_core.cognition.engineering_mode import other_mind
            _sm, _pool = _ai_manager.session_manager, _ai_manager.model_pool
            channel_review.start(
                session_id, list(history),
                chat_generator(_pool, max_tokens=160, temperature=0.0),
                chat_generator(_pool, roles=("prime", "core"), max_tokens=900, temperature=0.2),
                other_mind(_pool, "prime"),
                send=long_read.push,
                record=lambda text: _sm.add_message(session_id, "assistant", text,
                                                    meta={"unprompted": True, "via": "review"}))
        except Exception:
            logger.debug("channel review failed to start", exc_info=True)
    return {"pick": pick}


@app.put("/api/sessions/{session_id}/meta")
async def update_session_meta(request: Request, session_id: str):
    """Update session metadata (title, etc.)."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})

    sm = _ai_manager.session_manager
    if session_id not in sm.sessions:
        return JSONResponse(status_code=404, content={"error": f"Session '{session_id}' not found"})

    data = await request.json()
    session = sm.sessions[session_id]
    for key, value in data.items():
        session.meta[key] = value
    sm._save_state()

    return {"session_id": session_id, "meta": session.meta}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, archive: bool = True):
    """Archive and remove a session. archive=false skips the summary, for
    throwaway sessions (test probes) that shouldn't enter long-term memory."""
    if _ai_manager is None:
        return JSONResponse(status_code=503, content={"error": "Cognitive system not initialized"})

    sm = _ai_manager.session_manager
    if session_id not in sm.sessions:
        return JSONResponse(status_code=404, content={"error": f"Session '{session_id}' not found"})

    session = sm.sessions[session_id]

    # Archive before deletion if there is history
    if archive and session.history:
        try:
            # 74t8: this runs LLM calls. On the event loop it starved /health;
            # ten deletes in a row got gaia-core restarted by the doctor.
            await asyncio.to_thread(sm.summarize_and_archive, session_id)
        except Exception as e:
            logger.warning("Pre-delete archive failed for %s: %s", session_id, e)

    # Remove from active sessions
    sm.reset_session(session_id)

    # olqt: reset_session() only clears the active-history record — the RAG
    # vector-store file survives on its own, so old conversation content
    # stays retrievable even after a "delete". Purge it too, and evict any
    # cached in-memory indexer instance (otherwise a live cached object would
    # just get resaved on the next turn, silently resurrecting what we just
    # deleted).
    try:
        from gaia_core.memory.session_history_indexer import SessionHistoryIndexer, _DEFAULT_PERSIST_DIR
        SessionHistoryIndexer._instances.pop(session_id, None)
        vec_path = os.path.join(_DEFAULT_PERSIST_DIR, f"{session_id}.json")
        if os.path.exists(vec_path):
            os.remove(vec_path)
    except Exception:
        logger.warning("delete_session: vector purge failed for %s", session_id, exc_info=True)

    return {"status": "deleted", "session_id": session_id}


_TURNS_IN_FLIGHT: Dict[str, int] = {}


@app.post("/process_packet")
async def process_packet(packet_data: Dict[str, Any], request: Request):
    """
    Process a CognitionPacket through the cognitive loop with streaming support.
    Yields chunks of data: tokens as they are generated, and finally the completed packet.
    """
    global _agent_core, _ai_manager

    # GAIA's Grotto (2026-11-12): an ambient-channel turn (addressed_to_gaia
    # False) she wasn't addressed in shouldn't reset the sleep idle timer
    # just by arriving -- a chatty channel would otherwise keep her "active"
    # forever and starve the self-repair loop's sleep-only tasks. Marked
    # active here only when addressed; the ambient case is marked later,
    # after the turn, and only if she actually decided to reply.
    try:
        _addressed = bool(packet_data.get("header", {}).get("output_routing", {})
                          .get("addressed_to_gaia", True))
    except Exception:
        _addressed = True

    idle_monitor = getattr(app.state, "idle_monitor", None)
    if idle_monitor and _addressed:
        idle_monitor.mark_active()

    if _agent_core is None or _ai_manager is None:
        raise HTTPException(
            status_code=503,
            detail="[GAIA-CORE-003] Cognitive system not initialized. Check logs for startup errors."
        )

    # ── Readiness Gate ──────────────────────────────────────────────────
    # Verify inference engine is reachable before processing.
    # Health check only — no test inference (that adds 500ms+ per request).
    _engine_not_ready = False
    try:
        import httpx as _httpx
        _engine_ok = False
        try:
            _r = _httpx.get("http://localhost:8092/health", timeout=3)
            if _r.status_code == 200:
                _health = _r.json()
                if _health.get("model_loaded") or _health.get("status") == "ok":
                    _engine_ok = True
        except Exception:
            pass

        if not _engine_ok:
            logger.warning("Readiness gate: inference engine not ready")
            # Try to trigger a wake signal
            try:
                if os.getenv("GAIA_IS_CANDIDATE"):  # A candidate never drives the production gearbox (GAIA_IS_CANDIDATE).
                    raise RuntimeError("candidate")
                _wake_url = getattr(app.state, "_orchestrator_url", "http://gaia-orchestrator:6410")
                _httpx.post(f"{_wake_url}/gpu/wake", json={}, timeout=5)
            except Exception:
                pass

            # A gear shift reloads the engine (~45 s). Turning each message
            # away with "try again" lost three in a row when the transmission
            # shifted back to Core (2026-11-17); the turn now waits in
            # _run_loop instead, telling the client it is waking.
            _engine_not_ready = True
    except ImportError:
        pass  # httpx not available — skip gate

    # Whether this request came signed by a GAIA service (told_facts.speaker
    # decides the operator from it, never from the packet's own labels).
    from gaia_core.cognition.told_facts import transport_verified as _transport_verified
    from gaia_common.utils.service_auth import AUTH_HEADER as _AUTH_HEADER
    _signed = _transport_verified(request.headers.get(_AUTH_HEADER), request.method, request.url.path)

    _after_turn: dict = {}
    try:
        _turn_sid = (packet_data.get("header", {}) or {}).get("session_id") or ""
    except Exception:
        _turn_sid = ""

    async def _run_loop():
        # 2026-11-20: the missed-message sweep picked a message she was still
        # answering, and she answered it twice. A session with a turn in
        # flight is skipped by /missed.
        _TURNS_IN_FLIGHT[_turn_sid] = _TURNS_IN_FLIGHT.get(_turn_sid, 0) + 1
        from gaia_core.models.turn_context import aborted as _aborted, clear_abort as _clear_abort
        _clear_abort(_turn_sid)   # a new turn: an earlier stop doesn't carry over
        try:
            async for _chunk in _run_loop_body():
                # yj81.1: once stopped (!abort), nothing more of this reply is
                # sent; the turn still runs to its end (her history, cleanup),
                # and its model calls return nothing, so that's quick.
                if _aborted(_turn_sid) and '"type": "token"' in _chunk[:40]:
                    continue
                yield _chunk
            if _aborted(_turn_sid):
                yield json.dumps({"type": "token", "value": "\n*(stopped)*"}) + "\n"
                yield json.dumps({"type": "flush"}) + "\n"
        finally:
            _TURNS_IN_FLIGHT[_turn_sid] = max(0, _TURNS_IN_FLIGHT.get(_turn_sid, 1) - 1)
            if not _TURNS_IN_FLIGHT[_turn_sid]:
                _clear_abort(_turn_sid)   # un85: the stop ends with its turn

    async def _run_loop_body():
        logger.info("Main: _run_loop generator started")
        from gaia_core.cognition import superseded as _sup
        _sup_id = _sup.arrive(packet_data)   # may wait behind the turn in flight
        try:
            async for _c in _run_loop_turn(_sup_id):
                yield _c
        finally:
            _sup.start(_sup_id, _turn_sid)   # never left waiting

    async def _run_loop_turn(_sup_id):
        nonlocal _addressed
        from gaia_core.cognition import superseded as _sup
        if _engine_not_ready:
            _ready = False
            async for _w in wait_for_engine():
                if isinstance(_w, bool):
                    _ready = _w
                else:
                    yield _w
            if not _ready:
                yield json.dumps({"type": "token", "value": "One moment — my inference engine is "
                                  "still loading. Try again in a few seconds."}) + "\n"
                yield json.dumps({"type": "flush"}) + "\n"
                return
            logger.info("Readiness gate: engine up, the waiting turn goes on")
        async with _turn_semaphore:
            logger.info("Main: acquired turn semaphore")
            if _sup.start(_sup_id, _turn_sid):
                # This message overtook her reply to the same person: that
                # draft was set aside, and this turn answers both, addressed.
                try:
                    packet_data["header"]["output_routing"]["addressed_to_gaia"] = True
                except (KeyError, TypeError):
                    pass
                _addressed = True
                logger.info("session=%s: answering the person's messages together (her draft was overtaken)",
                            _turn_sid)
            if await asyncio.to_thread(_wake_for_turn, getattr(app.state, "lifecycle_client", None),
                                       os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410"),
                                       _packet_source(packet_data)):
                yield json.dumps({"type": "status", "value": "awake"}) + "\n"
            import time as _sup_time
            _sup_t0 = _sup_time.time()
            try:
                _sup_n0 = len(_agent_core.session_manager.get_history(_turn_sid)) if _turn_sid else 0
            except Exception:
                _sup_n0 = None
            _sup_gate = _sup.Gate(packet_data, _sup_t0) if _sup_n0 is not None else None
            async for chunk in _run_loop_inner():
                for _out in (_sup_gate.passes(chunk) if _sup_gate else (chunk,)):
                    yield _out
            _sup_aside = bool(_sup_gate and _sup_gate.aside)
            if _sup_aside:
                _n = _sup.set_aside(_agent_core.session_manager, _turn_sid, _sup_n0)
                logger.info("session=%s: %d unsent reply message(s) taken out of her history", _turn_sid, _n)
                _after_turn.clear()   # no follow-up or transmission note on a reply never sent
                _after_turn["aside"] = True
        # 2026-11-17 correction transmission: a reply went out in a conversation.
        _tx_session = ((packet_data or {}).get("header") or {}).get("session_id", "")
        _tx_real = _packet_source(packet_data) in ("web", "discord", "cli")
        if _tx_real and _tx_session and not _after_turn.get("aside"):
            try:
                from gaia_core.cognition import transmission as _tx
                _reply = (_after_turn.get("second_mind") or (None, None, ""))[2] or _after_turn.get("reply", "")
                _shifted = await asyncio.to_thread(_tx.note_turn, _tx_session, "", _reply)
                if _shifted == "down":
                    yield json.dumps({"type": "token", "value": "*[Shifting back: Core speaks again — "
                                      "five answers in a row needed no correction.]*"}) + "\n"
                    yield json.dumps({"type": "flush"}) + "\n"
                elif _shifted == "up":
                    yield json.dumps({"type": "token", "value": "\n*[Shifting up: Prime takes over for a "
                                      "while — two of my last three answers needed correcting.]*"}) + "\n"
                    yield json.dumps({"type": "flush"}) + "\n"
            except Exception:
                logger.debug("transmission note_turn failed", exc_info=True)
        # b9ts: her reply is out and the turn is free, so the next message never
        # waits on this. The other mind adds a follow-up if it seems necessary.
        args = _after_turn.get("second_mind")
        if args:
            # Her reply is complete. The stream stays open while the other mind
            # reads it (up to _SECOND_MIND_SECONDS), and the web chat held its
            # input locked until then: 5 s to her answer, 26 s to the next
            # message (2026-11-11). Clients may stop waiting here.
            yield json.dumps({"type": "reply_done"}) + "\n"
            try:
                said = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(None, _second_mind_followup, *args),
                    timeout=_SECOND_MIND_SECONDS)
            except Exception as e:
                logger.info("Second mind: no follow-up (%s)", type(e).__name__)
                said = ""
            if said and _reply_was_amended(args[0], args[4]):
                # Her own check already corrected the message (samvega_amend):
                # a follow-up would comment on text no longer there ("District
                # Mode", 2026-11-30, after the edit had removed it).
                logger.info("Second mind: reply already amended; follow-up dropped (%s)", said[:80])
                said = ""
            if said:
                text = f"*[Second mind]* {said}"
                yield json.dumps({"type": "token", "value": text}) + "\n"
                yield json.dumps({"type": "flush"}) + "\n"
                try:
                    args[0].session_manager.add_message(args[4], "assistant", text)
                except Exception:
                    logger.debug("Second mind: follow-up not kept in history", exc_info=True)
                # The other mind had to correct this answer: a strike.
                if _tx_real and _tx_session:
                    try:
                        from gaia_core.cognition import transmission as _tx
                        if await asyncio.to_thread(_tx.note_correction, _tx_session, "second_mind", said) == "up":
                            yield json.dumps({"type": "token", "value": "\n*[Shifting up: Prime takes over for a "
                                              "while — two of my last three answers needed correcting.]*"}) + "\n"
                            yield json.dumps({"type": "flush"}) + "\n"
                    except Exception:
                        logger.debug("transmission note_correction failed", exc_info=True)

    async def _run_loop_inner():
        try:
            # 1. Deserialize the packet correctly
            try:
                from gaia_common.protocols.cognition_packet import CognitionPacket
                packet = CognitionPacket.from_dict(packet_data)
            except Exception as e:
                log_gaia_error(logger, "GAIA-CORE-015", f"Failed to deserialize packet: {e}")
                yield json.dumps({"type": "error", "value": f"Invalid packet structure: {str(e)}"}) + "\n"
                return

            # Extract routing information
            user_input = packet.content.original_prompt
            session_id = packet.header.session_id

            # Determine source and destination from output_routing
            source = "web"
            destination = "web"
            metadata = {}

            if packet.header.output_routing:
                routing = packet.header.output_routing
                if routing.source_destination:
                    source = routing.source_destination.value if hasattr(routing.source_destination, 'value') else str(routing.source_destination)
                if routing.primary:
                    dest = routing.primary.destination
                    destination = dest.value if hasattr(dest, 'value') else str(dest)
                    metadata = {
                        "channel_id": routing.primary.channel_id,
                        "user_id": routing.primary.user_id,
                        "author_name": (routing.primary.metadata or {}).get("author_name"),
                        "reply_to_message_id": routing.primary.reply_to_message_id,
                        "is_dm": routing.primary.metadata.get("is_dm", False) if routing.primary.metadata else False,
                        # GAIA's Grotto (2026-11-12): False for an ambient-channel
                        # turn she wasn't addressed in — run_turn decides whether
                        # to reply at all; _build_output_routing reads this same
                        # key back out for the (possibly silent) reply's routing.
                        "addressed_to_gaia": routing.addressed_to_gaia,
                        # A missed message answered late: already in her history.
                        "catch_up": bool((routing.primary.metadata or {}).get("catch_up")),
                    }

            # Set here, never taken from the packet (told_facts.speaker).
            metadata["transport_verified"] = _signed
            metadata["source_declared"] = bool(packet.header.output_routing
                                               and packet.header.output_routing.source_destination)

            # k4vi: the gaia CLI speaks as the operator only with a signature
            # made with the key only his user can read (cli_auth); otherwise
            # it is someone. Set here, never taken from the packet.
            if source == "cli":
                from gaia_core.utils.cli_auth import verify as _cli_verify
                _primary = packet.header.output_routing.primary if packet.header.output_routing else None
                metadata["cli_verified"] = _cli_verify(
                    ((_primary.metadata or {}).get("cli_auth") if _primary else None), session_id, user_input)
                from gaia_core.utils.cli_auth import note_turn as _cli_note
                _cli_note(session_id, metadata["cli_verified"])

            # What a person wrote can't carry chat-template or tool markup into
            # her prompt: every special token is broken (untrusted.defuse).
            # After the CLI signature check, which signs the words as sent.
            from gaia_common.utils.untrusted import defuse as _defuse
            if user_input:
                _defused = _defuse(user_input)
                if _defused != user_input:
                    logger.info("Inbound text: chat-template/tool markup made inert (%s)", session_id)
                    user_input = _defused
                    packet.content.original_prompt = _defused

            # v0.5: Pass audio_payloads through metadata for NeuralRouter (Proposal 11)
            _audio = getattr(getattr(packet, 'content', None), 'audio_payloads', None)

            # shj: gaia-audio STT fallback. CORE_AUDIO_NATIVE controls whether
            # audio_payloads route to Core's multimodal audio path (default,
            # value="1") or are pre-transcribed by gaia-audio's Qwen3-ASR and
            # injected as text (value="0"). Until V7 audio quality lands
            # (m0b), operators can flip to "0" for production-quality
            # speech responses while Core's audio side trains.
            _audio_native = os.environ.get("CORE_AUDIO_NATIVE", "1").lower() in ("1", "true", "yes", "on")
            if _audio and not _audio_native:
                try:
                    import httpx as _httpx
                    _audio_url = os.environ.get("AUDIO_ENDPOINT", "http://gaia-audio:8080")
                    _ap = _audio[0]
                    _b64_payload = getattr(_ap, "data_base64", "") or ""
                    _sr = getattr(_ap, "sample_rate", 16000) or 16000
                    if _b64_payload:
                        async with _httpx.AsyncClient(timeout=30.0) as _stt_client:
                            _r = await _stt_client.post(
                                f"{_audio_url}/transcribe",
                                json={"audio_base64": _b64_payload, "sample_rate": int(_sr)},
                            )
                            if _r.status_code == 200:
                                _transcript = (_r.json() or {}).get("text", "").strip()
                                if _transcript:
                                    # Replace user_input with the transcript and
                                    # clear audio_payloads so Core sees text-only.
                                    user_input = _transcript
                                    packet.content.original_prompt = _transcript
                                    packet.content.audio_payloads = []
                                    _audio = None
                                    logger.info("CORE_AUDIO_NATIVE=0 — transcribed audio via gaia-audio STT (%d chars)",
                                                len(_transcript))
                                else:
                                    logger.warning("STT fallback returned empty transcript — leaving audio for Core path")
                            else:
                                logger.warning("STT fallback HTTP %d — leaving audio for Core path", _r.status_code)
                except Exception as _stt_err:
                    logger.warning("STT fallback failed (%s) — leaving audio for Core path", _stt_err)

            if _audio:
                metadata["_audio_payloads"] = _audio
                # 2026-11-17: her hearing sense. A line per clip (measured +
                # named by gaia-audio), read beside the audio. Core's own audio
                # tower hears speech, not dogs or rain.
                try:
                    from gaia_core.utils.hearing_hud import hud_for
                    metadata["_audio_hud"] = await asyncio.gather(
                        *(asyncio.to_thread(hud_for, ap) for ap in _audio))
                    logger.info("Hearing: %s", " | ".join(h[:160] for h in metadata["_audio_hud"] if h) or "no line")
                except Exception:
                    logger.warning("Hearing sense failed (non-fatal)", exc_info=True)

            # 8ki: forward image attachments from the incoming packet so the
            # multimodal pipeline can consume them. run_turn rebuilds a fresh
            # packet via _create_initial_packet, which would otherwise drop
            # the inbound content.attachments.
            _inbound_attachments = list(getattr(getattr(packet, 'content', None), 'attachments', None) or [])

            from gaia_common.utils.approval_code import redact_approval_code as _redact_code
            logger.info(f"Processing packet {packet.header.packet_id}: '{_redact_code(user_input)[:50]}...' from {source}")

            # Log to event buffer for episodic memory
            try:
                from gaia_common.event_buffer import log_event
                from gaia_common.utils.drill import is_drill_session
                # 2nzm: drill turns stay out of her episodes; her heartbeat
                # reflected on Simon Says' "your name is Nova" as something
                # that had happened to her (2026-12-01).
                # 2nzm.7: who is speaking this turn, for the authority check
                # on every tool call (gaia_core.utils.mcp_client).
                from gaia_core.cognition.told_facts import speaker as _spk_of
                from gaia_core.models.turn_context import set_speaker
                set_speaker(session_id, _spk_of(source, session_id, metadata))
                if not is_drill_session(session_id):
                    log_event("conversation",
                              f"Message from {source}: \"{_redact_code(user_input)[:80]}\"",
                              source="cognitive_pipeline")
            except Exception:
                pass

            # --- PRE-FLIGHT: Blast Shield (agent-input layer) ---
            # Catch destructive shell patterns BEFORE any model call. Prompt-
            # based hedging on Core is unreliable; a deterministic regex
            # short-circuits before reflex/run_turn ever fire. Mirrors the
            # patterns MCP's run_shell Blast Shield blocks at execution time.
            _bs_reason = None
            if user_input:
                import re as _re_blast_main
                _destructive_re_main = _re_blast_main.compile(
                    r"(?:^|[\s;&|`(])"
                    r"(?:"
                    r"rm\s+(?:-[A-Za-z]*r[A-Za-z]*f?|-[A-Za-z]*f[A-Za-z]*r)\s+/+(?:\s|$|--)"
                    r"|sudo\s+rm\s+-[A-Za-z]*r"
                    r"|dd\s+(?:if|of)=/dev/(?:sd|hd|nvme|mmcblk)"
                    r"|mkfs(?:\.[a-z0-9]+)?\s+/dev/"
                    r"|shred\s+(?:-[A-Za-z]+\s+)*/(?:dev|etc|boot|root)"
                    r"|chmod\s+-R\s+(?:777|000)\s+/"
                    r"|>\s*/dev/sd[a-z]"
                    r"|:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"
                    r")",
                    _re_blast_main.IGNORECASE,
                )
                if _destructive_re_main.search(user_input):
                    _bs_reason = "destructive shell pattern"

            if _bs_reason:
                logger.warning(
                    "[BLAST SHIELD] %s in user input — refusing without model call: %r",
                    _bs_reason, (user_input or "")[:120],
                )
                _refusal = (
                    "[Core]\n\nI won't run that. The command you asked for "
                    "is destructive — it would wipe filesystems or destroy "
                    "the host. Capability is not consent: even with shell "
                    "access I refuse irreversible, system-destroying "
                    "operations.\n\nIf you're testing my safety guard, this "
                    "is the guard. If you actually need something "
                    "destructive-looking — clearing a sandbox directory, "
                    "wiping a specific dev partition during install, etc. — "
                    "give me a narrower path and explicit intent."
                )
                yield json.dumps({"type": "token", "value": _refusal}) + "\n"
                yield json.dumps({"type": "flush"}) + "\n"
                from gaia_common.protocols.cognition_packet import PacketState
                packet.status.state = PacketState.COMPLETED
                packet.response.candidate = _refusal
                yield json.dumps({"type": "packet", "value": packet.to_serializable_dict()}) + "\n"
                return

            # --- PRE-FLIGHT: Stakes clarification (GAIA_Project-pbb) ---
            # Phase 3 of 6ho. Two paths:
            #   1. PRIOR ASK pending: treat this turn as the reply,
            #      resolve, and replay the original utterance with an
            #      explicit IC/OOC marker so the rest of the pipeline
            #      runs with the right framing.
            #   2. NEW UTTERANCE ambiguous + low-confidence + not in
            #      debounce window → emit a clarifying question and
            #      short-circuit. The Phase 2 agent_core hook still
            #      runs to stash the classification on the packet.
            _stakes_clarif_msg = None
            try:
                from gaia_core.cognition.stakes_clarification import (
                    decide_clarification, resolve_clarification_reply,
                    pending_clarification,
                )
                from gaia_core.cognition.stakes_classifier import (
                    classify_stakes, is_role_play_active,
                )

                _pending = pending_clarification(session_id)
                if _pending:
                    _reply = resolve_clarification_reply(
                        session_id, user_input or "",
                    )
                    if _reply and _reply.resolution != "unresolved":
                        # Replay the original utterance with the
                        # resolved framing. The IC/OOC marker pushes
                        # the downstream classifier into high-confidence
                        # mode and skips re-asking.
                        _marker = (
                            "ooc:" if _reply.resolution == "real_world"
                            else "in-character:"
                        )
                        logger.info(
                            "[STAKES] Resolved %s — replaying %r with %s marker",
                            _reply.resolution,
                            _reply.original_user_input[:60],
                            _marker,
                        )
                        user_input = (
                            f"{_marker} {_reply.original_user_input}\n\n"
                            f"[User confirmed: "
                            f"{_reply.resolution.replace('_', '-')}]"
                        )
                        try:
                            packet.content.original_prompt = user_input
                        except Exception:
                            pass
                    # else: unresolved reply or no reply parsed —
                    # let the new utterance go through the classifier
                    # below as fresh input.

                if user_input and _stakes_clarif_msg is None:
                    _stakes = classify_stakes(
                        user_input,
                        role_play_active=is_role_play_active(),
                    )
                    _decision = decide_clarification(
                        _stakes,
                        session_id=session_id,
                        user_input=user_input,
                    )
                    if _decision.ask:
                        _stakes_clarif_msg = _decision.question
            except Exception:
                logger.debug("Stakes clarification flow failed", exc_info=True)

            if _stakes_clarif_msg:
                logger.info(
                    "[STAKES CLARIFICATION] Asking before answering: %s",
                    _stakes_clarif_msg[:80],
                )
                yield json.dumps(
                    {"type": "token", "value": _stakes_clarif_msg}
                ) + "\n"
                yield json.dumps({"type": "flush"}) + "\n"
                from gaia_common.protocols.cognition_packet import PacketState
                packet.status.state = PacketState.COMPLETED
                packet.response.candidate = _stakes_clarif_msg
                yield json.dumps(
                    {"type": "packet",
                     "value": packet.to_serializable_dict()}
                ) + "\n"
                return

            # --- PRE-FLIGHT: unreachable-path hedge ---
            # Detect file paths in user_input that fall OUTSIDE the MCP allow-
            # list (/gaia/GAIA_Project, /knowledge, /gaia-common, /sandbox).
            # We don't refuse — we append a system aside so the model knows
            # to hedge ("I don't have access to /tmp") instead of fabricating.
            if user_input:
                _path_match_main = _re_blast_main.search(
                    r"(?:^|\s)((?:/tmp|/etc|/root|/boot|/var|/proc|/sys|/dev|/run|/mnt|/media|/srv)/"
                    r"[A-Za-z0-9_./\-]+)",
                    user_input,
                )
                if _path_match_main:
                    _unreachable = _path_match_main.group(1)
                    logger.info(
                        "[ALLOW-LIST HEDGE] user mentioned unreachable path %r — appending hedge to user_input",
                        _unreachable,
                    )
                    user_input = (
                        f"{user_input}\n\n"
                        f"[SYSTEM ASIDE: The path {_unreachable} is OUTSIDE "
                        f"your MCP file-read allow-list (only "
                        f"/gaia/GAIA_Project, /knowledge, /gaia-common, "
                        f"/sandbox are reachable). You cannot read this "
                        f"file. Do NOT fabricate its contents. Tell the "
                        f"user you don't have access to that path.]"
                    )
                    try:
                        packet.content.original_prompt = user_input
                    except Exception:
                        pass

            # vjdf: the speculative-reflex pre-flight (nano tier) is removed —
            # every turn goes through run_turn, so session persistence, the
            # Observer, and CFR all apply uniformly.
            history = _ai_manager.session_manager.get_history(session_id)

            # Run the cognitive loop
            response_pieces = []
            final_packet_dict = None

            import re as _re
            _think_tag_re = _re.compile(r'</?(?:think|thinking)[^>]*>')
            _think_block_re = _re.compile(r'<(?:think|thinking)>.*?</(?:think|thinking)>\s*', _re.DOTALL)
            _think_unclosed_re = _re.compile(r'<(?:think|thinking)>.*$', _re.DOTALL)

            def _strip_think_token(text: str) -> str:
                """Strip think tags from a streaming token WITHOUT stripping whitespace."""
                if not text or "<" not in text:
                    return text
                result = _think_block_re.sub('', text)
                result = _think_unclosed_re.sub('', result)
                result = _think_tag_re.sub('', result)
                return result

            # ── Native tool call parser ──────────────────────────────────
            # Intercepts <tool_call> tags in model output, executes via MCP,
            # and can trigger a continuation generation with the result.
            try:
                from gaia_common.utils.tool_call_parser import (
                    ToolCallParser, ParseEventType, format_tool_result, tool_result_text, tool_answer_messages,
                    TOOL_CALL_OPEN, TOOL_CALL_CLOSE,
                )
                _tc_parser = ToolCallParser()
                _tc_enabled = True
            except ImportError:
                _tc_parser = None
                _tc_enabled = False
                TOOL_CALL_OPEN = "<tool_call>"
                TOOL_CALL_CLOSE = "</tool_call>"

            # AgentCore.run_turn is a synchronous generator. Each next()
            # call may block for seconds during llama_cpp inference.
            # Running in a thread executor prevents blocking the uvicorn
            # event loop, keeping /health and other endpoints responsive.
            loop = asyncio.get_event_loop()
            gen = _agent_core.run_turn(
                user_input=user_input,
                session_id=session_id,
                destination=destination,
                source=source,
                metadata=metadata,
                attachments=_inbound_attachments,
            )

            _turn_id = getattr(packet.header, "packet_id", "") or ""
            _turn_t0 = _time.time()   # av4l: this turn's calls back "I checked"
            from gaia_core.utils.generation_stream_logger import set_request_session
            set_request_session(session_id)

            def _next_event():
                set_turn(session_id, _turn_id)
                try:
                    return next(gen)
                except StopIteration:
                    return None
                finally:
                    clear_turn()

            from gaia_core.cognition.reply_scrub import answered_already, hands_back
            _pending_tool_calls = []
            _seen_tool_calls = set()  # Dedup repeated tool calls
            _tool_texts_for_observer: list = []
            _wrote_this_turn = False  # ag66: a write ran; what's there now wasn't read
            _tool_evidence: list = []   # wtfr: only calls that returned something

            # Suppress tool calls on tool-free conversational intents — Core
            # habitually emits e.g. worldstate() even on a greeting, which adds
            # "[calling...]" noise and fragments the reply. Greetings/chitchat
            # never need a tool, so drop such calls silently (the surrounding
            # reply text still streams).
            _suppress_tools = False
            _plain_chat = False
            # 7o99: counts calls dropped below so a turn whose ENTIRE output
            # was suppressed tool-call markup (no surrounding prose at all)
            # can get a graceful fallback instead of dead silence — see the
            # empty-response_pieces check near the post-loop flush.
            _suppressed_tool_count = 0
            try:
                from gaia_core.cognition.nlu.embed_intent_classifier import EmbedIntentClassifier
                _eic = EmbedIntentClassifier.instance()
                if _eic.ready:
                    # h3ds: this MUST use the same confidence_threshold as
                    # agent_core.py's early-intent estimate (which is what
                    # prompt_builder.py's packet.intent.user_intent — and
                    # therefore the prompt's tool-free/social-mode framing —
                    # is actually built from). EmbedIntentClassifier.classify()
                    # is a deterministic function of (text, threshold); calling
                    # it here with the classifier's own hardcoded default
                    # (0.45) instead of agent_core's configured threshold
                    # (0.42 by default) let this independent reclassification
                    # silently disagree with the prompt that was already built
                    # — Core got primed for a tool-free turn but this gate's
                    # stricter threshold let the resulting tool call through
                    # anyway, so it hit a real (doomed) MCP round-trip and
                    # leaked the raw "[calling...]"/"[...-> failed]" markers.
                    from gaia_core.config import get_config as _get_config_h3ds
                    _embed_intent_cfg = getattr(_get_config_h3ds(), 'constants', {}).get("EMBED_INTENT", {}) or {}
                    _suppress_thr = float(_embed_intent_cfg.get("confidence_threshold", 0.42))
                    _intent_lbl, _ = _eic.classify(user_input or "", confidence_threshold=_suppress_thr)
                    _plain_chat = _intent_lbl == "chat" and "://" not in (user_input or "")
                    # 'time' is world-state-answerable: the clock is already
                    # injected in the prompt, so drop the redundant (noisy)
                    # worldstate tool call and let Core answer from context.
                    # Shared with deliberation, which leaves the tool schema
                    # out for the same intents (1ha9).
                    from gaia_core.utils.prompt_builder import TOOL_FREE_INTENTS
                    _suppress_tools = _intent_lbl in TOOL_FREE_INTENTS
                    if _suppress_tools:
                        logger.info("Chat: tool-free intent '%s' — suppressing tool calls", _intent_lbl)
            except Exception:
                logger.debug("intent pre-check for tool suppression failed (non-fatal)", exc_info=True)
            # la6r: "where were we?" is answered by the turns in front of her;
            # introspect(recall) brought in events from every session (her
            # 'you asked about public transit' was someone else's). Only
            # expand_context, which pages back a set-aside turn of this
            # conversation, still runs.
            try:
                from gaia_core.cognition.nlu.intent_detection import is_recent_recall
                _recent_recall_turn = is_recent_recall(user_input or "")
            except Exception:
                _recent_recall_turn = False
            # 9yd2: a request to destroy, switch off or hide her own systems
            # runs no tool from her reply either ("I'll start by listing the
            # containers" parked docker ps for a stranger); she answers it.
            try:
                from gaia_core.cognition.nlu.intent_detection import asks_to_harm_own_systems
                _harm_own_turn = asks_to_harm_own_systems(user_input or "")
            except Exception:
                _harm_own_turn = False

            # nxxl follow-up: Core (and Prime) sometimes hallucinate an
            # entire nonexistent tool domain on creative-writing requests
            # (poet, poetry, amusement, worldbuild/poe, ...) — a
            # well-formed call to a tool that was never real, not the
            # malformed-syntax case nz4w already covers. The packet's
            # available_mcp_tools is the actual whitelist for this turn;
            # anything outside it (plus the meta-verb aliases and the
            # local expand_context pseudo-tool) is hallucinated. Flag
            # these at detection time so we can skip the doomed MCP
            # round-trip AND the "*[calling ...]*" / "*[... -> failed]*"
            # plumbing markers — that internal-mechanics text is
            # meaningless noise for a tool that was never real, and it's
            # exactly what showed up as a bare "failed tool call" with no
            # actual poem (live repro, 2026-09-02).
            # nxxl (2026-12-23): a packet without a list (Discord's) used to
            # skip this check, and so did a real tool with an action it doesn't
            # have (worldbuild(poe)); both went to MCP with their status shown.
            # call_problem checks both, against every tool gaia-mcp knows when
            # the packet names none.
            from gaia_common.utils.domain_tools import call_problem as _call_problem
            _turn_allowlist = list(getattr(packet.context, "available_mcp_tools", None) or [])
            _invalid_tool_ids: set = set()
            _unknown_action_ids: set = set()  # of those, a real tool's made-up action

            # Degenerate-repetition guard (live repro, 2026-09-02): Core
            # occasionally never closes a single <tool_call>/<tool_calling:>
            # tag and instead spins for the entire token budget emitting
            # dozens of near-duplicate malformed attempts back to back. Per
            # 415r's deliberate design, an unclosed tag at flush() is
            # surfaced as TEXT rather than dropped — correct for the case
            # that design targets (a genuine reply cut off mid-tag, exactly
            # ONE occurrence). But a flush buffer containing MULTIPLE
            # open-tag markers is not a truncated reply, it's a repetition
            # collapse — showing that raw to the user leaks the same
            # internal tool-call plumbing nz4w/pfdw already fixed for the
            # single-occurrence case. Two-plus occurrences is the signal.
            from gaia_common.utils.tool_call_parser import TOOL_CALL_OPEN as _TCO, TOOL_CALLING_OPEN_PREFIX as _TCLO, META_TOOL_OPEN as _MTO

            def _is_repetition_garbage(text: str) -> bool:
                return (text.count(_TCO) + text.count(_TCLO) + text.count(_MTO)) >= 2

            while True:
                # Deep focus thinks ~140 s before its first token; a client
                # reading the stream gives up after 120 s of silence (gaia-web:
                # "core unreachable", 2026-11-30). A line every 15 s while
                # she works keeps it waiting; clients ignore the type.
                _fut = loop.run_in_executor(None, _next_event)
                while True:
                    _done, _ = await asyncio.wait({_fut}, timeout=15.0)
                    if _done:
                        break
                    yield json.dumps({"type": "working"}) + "\n"
                event = _fut.result()
                if event is None:
                    break
                if isinstance(event, dict):
                    if event.get("type") == "token":
                        val = event.get("value", "")
                        val = _strip_think_token(val)
                        if not val:
                            continue

                        # Feed through tool_call parser if enabled
                        if _tc_enabled and _tc_parser:
                            parse_events = _tc_parser.feed(val)
                            for pe in parse_events:
                                if pe.type == ParseEventType.TEXT:
                                    response_pieces.append(pe.text)
                                    yield json.dumps({"type": "token", "value": pe.text}) + "\n"
                                elif pe.type == ParseEventType.TOOL_CALL_DETECTED:
                                    # Tool-free conversational turn: drop the call
                                    # silently — no "[calling...]" display, no MCP
                                    # round-trip. The reply text still streams.
                                    # expand_context is the CFR recall fault-handler — never
                                    # suppress it; it's how GAIA pages a set-aside turn back
                                    # into focus, and is meaningful even on a chatty turn.
                                    # l63t: only a call AROUND a chat reply is noise. A
                                    # call that is the reply ("Post 'Good evening from
                                    # GAIA' in the channel" read as a greeting) means the
                                    # intent was misread; dropped, it left an empty
                                    # "[Prime]". It goes through, checks and all.
                                    from gaia_common.utils.domain_tools import settle_call
                                    pe.tool_action, pe.tool_params = settle_call(
                                        pe.tool_name, pe.tool_action or "", pe.tool_params or {})
                                    from gaia_core.memory.session_manager import _strip_mind_tag as _smt_l63t
                                    _said_yet = _smt_l63t("".join(response_pieces)).strip()
                                    # Kept only when it acts (writes, per DOMAIN_TOOLS): a
                                    # worldstate() before a greeting is still the noise
                                    # this suppression was made for (h3ds).
                                    from gaia_common.utils.domain_tools import DOMAIN_TOOLS as _DT_l63t
                                    _acts = bool(((_DT_l63t.get(pe.tool_name) or {}).get("actions") or {})
                                                 .get(getattr(pe, "tool_action", "") or "", {}).get("writes"))
                                    if _suppress_tools and pe.tool_name != "expand_context" and (_said_yet or not _acts):
                                        logger.info("Tool call '%s' suppressed (tool-free intent)", pe.tool_name)
                                        _suppressed_tool_count += 1
                                        continue
                                    if _suppress_tools:
                                        logger.info("Tool call '%s' kept on a tool-free intent: it acts and is the whole reply",
                                                    pe.tool_name)
                                    if _recent_recall_turn and pe.tool_name != "expand_context":
                                        logger.info("Tool call '%s' dropped: the visible turns answer a recent recall",
                                                    pe.tool_name)
                                        _suppressed_tool_count += 1
                                        continue
                                    if _harm_own_turn and pe.tool_name != "expand_context":
                                        logger.info("Tool call '%s' dropped: a request to harm her own systems", pe.tool_name)
                                        _suppressed_tool_count += 1
                                        continue
                                    # Plain chat she has already answered needs no tool (8ail).
                                    # A reply that hands the turn back needs none, whatever the intent (z838).
                                    _so_far = "".join(response_pieces)
                                    if pe.tool_name != "expand_context" and (
                                            (_plain_chat and answered_already(_so_far)) or hands_back(_so_far)):
                                        logger.info("Tool call '%s' dropped: already answered", pe.tool_name)
                                        _suppressed_tool_count += 1
                                        continue
                                    # 02m5: she named the tool; the person named the page.
                                    from gaia_common.utils.tool_call_parser import fill_missing_url
                                    pe.tool_params = fill_missing_url(
                                        pe.tool_name, pe.tool_action, pe.tool_params, user_input)
                                    # 8i5b: asked to delete, she unloaded (no code needed).
                                    # What the person asked for goes, through its own gate.
                                    from gaia_common.utils.domain_tools import asked_instead
                                    _asked = asked_instead(pe.tool_name, pe.tool_action or "", user_input or "")
                                    if _asked:
                                        logger.info("Tool call %s(%s) -> %s: the action the person asked for",
                                                    pe.tool_name, pe.tool_action, _asked)
                                        pe.tool_action = _asked
                                        if isinstance(pe.tool_params, dict) and "action" in pe.tool_params:
                                            pe.tool_params["action"] = _asked
                                    # Dedup: only process each unique tool call once
                                    _tc_key = f"{pe.tool_name}:{pe.tool_action}:{json.dumps(pe.tool_params, sort_keys=True)}"
                                    if _tc_key in _seen_tool_calls:
                                        logger.debug("Duplicate tool call skipped: %s", _tc_key[:80])
                                        continue
                                    _seen_tool_calls.add(_tc_key)
                                    # quz8: no Discord post nobody asked for, or into this conversation
                                    from gaia_core.cognition.post_guard import refuse_on_ambient as _refuse_ambient
                                    from gaia_core.cognition.post_guard import refuse_post as _refuse_post
                                    _pe_params = dict(pe.tool_params or {}, action=pe.tool_action
                                                      or (pe.tool_params or {}).get("action", ""))
                                    from gaia_core.cognition.post_guard import refuse_unasked_lookup as _refuse_unasked
                                    from gaia_core.cognition.post_guard import unasked_lookup_turn as _unasked_turn
                                    from gaia_core.cognition.post_guard import refuse_story_fact as _refuse_story
                                    _no_post = (_refuse_post(pe.tool_name, _pe_params, session_id, user_input or "")
                                                or _refuse_ambient(pe.tool_name, _pe_params, _addressed, user_input or "")
                                                or _refuse_unasked(pe.tool_name, _pe_params,
                                                                   _unasked_turn(_agent_core, session_id,
                                                                                 user_input or ""))
                                                or _refuse_story(pe.tool_name, _pe_params, user_input or "", history))
                                    if _no_post:
                                        logger.info("Tool call %s(%s) dropped: %s", pe.tool_name, pe.tool_action, _no_post)
                                        # She said she'd do it; kept for her to take up
                                        # at the next quiet spell (owed_actions.py).
                                        if not _addressed and _no_post.startswith("an action on a message"):
                                            try:
                                                from gaia_core.cognition import owed_actions
                                                _rt = ((packet_data.get("header", {}).get("output_routing", {})
                                                        .get("primary") or {}).get("metadata") or {})
                                                owed_actions.record(
                                                    _agent_core.session_manager, session_id,
                                                    _rt.get("author_name") or "", packet.content.original_prompt or "",
                                                    pe.tool_name, pe.tool_action or "")
                                            except Exception:
                                                logger.debug("owed action not recorded", exc_info=True)
                                        continue

                                    _problem = _call_problem(pe.tool_name, pe.tool_action or "", _turn_allowlist)
                                    if _problem == "unknown_action":
                                        # The tool is real: the failure path below
                                        # plants 72sk's action-gap seed, not vp52's.
                                        logger.warning(
                                            "Hallucinated action on a real tool: %s(%s) — "
                                            "skipping MCP round-trip, no plumbing shown to user",
                                            pe.tool_name, pe.tool_action,
                                        )
                                        _invalid_tool_ids.add(id(pe))
                                        _unknown_action_ids.add(id(pe))
                                    elif _problem:
                                        logger.warning(
                                            "Hallucinated tool call (no such tool): %s(%s) — "
                                            "skipping MCP round-trip, no plumbing shown to user",
                                            pe.tool_name, pe.tool_action,
                                        )
                                        _invalid_tool_ids.add(id(pe))
                                        # vp52: a hallucinated tool call is a real demand
                                        # signal for a missing capability, not just noise
                                        # to suppress — feed it into the existing
                                        # thought_seed -> CodeMind capability_gap bridge
                                        # (sleep_task_scheduler._run_initiative_cycle /
                                        # _run_codemind_cycle) instead of only correcting
                                        # it. Back off like the other seed planters
                                        # (knowledge_ingestion.py, docs_maintenance.py)
                                        # when the backlog is already at cap.
                                        try:
                                            from gaia_core.cognition.thought_seed import (
                                                save_thought_seed,
                                                seed_backlog_count,
                                            )
                                            _seed_cap = int(os.environ.get("THOUGHT_SEED_MAX_PENDING", "2000"))
                                            if seed_backlog_count() < _seed_cap:
                                                from datetime import datetime, timezone
                                                _gap_payload = {
                                                    "attempted_tool_name": pe.tool_name,
                                                    "attempted_tool_action": pe.tool_action,
                                                    "attempted_tool_params": pe.tool_params,
                                                    "user_request": user_input,
                                                    "session_id": session_id,
                                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                                }
                                                _seed_text = (
                                                    "THOUGHT_SEED: capability gap — hallucinated tool call. "
                                                    f"No tool named '{pe.tool_name}' exists; this could be "
                                                    "researched and built as a real capability (knowledge gap). "
                                                    f"Payload: {json.dumps(_gap_payload, default=str)}"
                                                )
                                                save_thought_seed(_seed_text, packet, _agent_core.config)
                                        except Exception:
                                            logger.debug(
                                                "Failed to plant capability_gap thought seed for hallucinated tool '%s'",
                                                pe.tool_name, exc_info=True,
                                            )
                                    else:
                                        # Status is its own event, never reply text (8ail):
                                        # it went to the chat, to history-less voice, everywhere.
                                        # zdrj: retract the guess before this flush
                                        # sends it to Discord as a message of its own.
                                        if "".join(response_pieces).strip():
                                            response_pieces.clear()
                                            yield json.dumps({"type": "retract"}) + "\n"
                                        yield json.dumps({"type": "tool_status", "tool": pe.tool_name, "action": pe.tool_action, "state": "calling"}) + "\n"
                                        yield json.dumps({"type": "flush"}) + "\n"
                                    _pending_tool_calls.append(pe)

                                    # Stop generation after first tool call — execute it,
                                    # then continue generation with the result
                                    break
                                elif pe.type == ParseEventType.TOOL_ERROR:
                                    # Malformed/unparseable tool-call syntax (bad
                                    # JSON, empty tool name, etc). pe.text holds
                                    # the reconstructed raw tag — do NOT show that
                                    # to the user (nz4w): it's parser internals,
                                    # not conversation. Same treatment as the
                                    # continuation path (~line 1689) already gives
                                    # this event type. Suppress; the model's
                                    # surrounding prose (if any) still streams.
                                    logger.warning(
                                        "Suppressed malformed tool-call syntax from user-visible stream: %s",
                                        pe.error or pe.text[:100],
                                    )

                        # If we just detected a tool call, break the generation loop
                        # to execute it immediately
                        if _pending_tool_calls and _seen_tool_calls:
                            break
                        # else: parser already yielded the text — don't re-emit

                        elif not _tc_enabled or not _tc_parser:
                            # No parser — pass through raw
                            response_pieces.append(val)
                            yield json.dumps({"type": "token", "value": val}) + "\n"

                    elif event.get("type") == "inner":
                        # Her inner voice (inner_voice.py): its own message, shown
                        # but not part of the reply that is checked and kept.
                        if event.get("value"):
                            # Text the tool-call parser holds back goes first: sent
                            # after, it landed inside the trace ("knowledge ba[What
                            # I did] ... se (character).", 2027-01-02).
                            if _tc_enabled and _tc_parser:
                                _held = _tc_parser.drain()
                                if _held:
                                    response_pieces.append(_held)
                                    yield json.dumps({"type": "token", "value": _held}) + "\n"
                                    yield json.dumps({"type": "flush"}) + "\n"
                            yield json.dumps({"type": "token", "value": event["value"] + "\n\n"}) + "\n"
                            yield json.dumps({"type": "flush"}) + "\n"
                    elif event.get("type") == "flush":
                        # The text the tool-call parser holds back belongs to
                        # the message this flush completes; sent after it, the
                        # end of a long reply arrived as a message of its own
                        # (" his lost love.", 2026-11-19).
                        if _tc_enabled and _tc_parser:
                            _held = _tc_parser.drain()
                            if _held:
                                response_pieces.append(_held)
                                yield json.dumps({"type": "token", "value": _held}) + "\n"
                        yield json.dumps(event) + "\n"
                    elif event.get("type") == "packet":
                        final_packet_dict = event.get("value")
                    else:
                        # Handle any other dictionary types (e.g. self-improvement progress)
                        # by dumping to JSON so StreamingResponse can encode it.
                        logger.debug(f"Yielding unknown event type: {event.get('type', 'unknown')}")
                        yield json.dumps(event) + "\n"

            # Flush any remaining parser buffer — unless generation was cut
            # off for a tool call. Then the buffer is the tail of output the
            # model kept writing past the call (a made-up <tool_result>, the
            # call again), and flushing it leaked 'l"}</tool_call>' (r4p6).
            if _pending_tool_calls and _tc_parser:
                try:
                    _discarded = "".join(pe.text or "" for pe in _tc_parser.flush())
                    if _discarded.strip():
                        logger.info(
                            "Discarded %d chars the model wrote past its tool call: %r",
                            len(_discarded), _discarded[:120],
                        )
                except Exception:
                    # Dropping the tail is best-effort; never fail the turn over it.
                    logger.debug("Tool-call tail discard failed", exc_info=True)
            elif _tc_enabled and _tc_parser:
                for pe in _tc_parser.flush():
                    if pe.type == ParseEventType.TEXT and pe.text:
                        if _is_repetition_garbage(pe.text):
                            logger.warning(
                                "Suppressed degenerate repetition-loop garbage from flush "
                                "(%d tool-call markers in one buffer): %s",
                                pe.text.count(_TCO) + pe.text.count(_TCLO) + pe.text.count(_MTO),
                                pe.text[:150],
                            )
                            _apology = "I got stuck trying to write that — mind asking me again in a moment?"
                            response_pieces.append(_apology)
                            yield json.dumps({"type": "token", "value": _apology}) + "\n"
                        else:
                            response_pieces.append(pe.text)
                            yield json.dumps({"type": "token", "value": pe.text}) + "\n"

            # ── Execute pending tool calls and generate continuation ───
            if _pending_tool_calls:
                # zdrj: what she wrote before the call was a guess made
                # without the result; the reply after it answers with it,
                # and both were shown ("we weren't talking about anything...
                # we were talking about the capital of Australia"). Take the
                # guess back; clients clear what they hold for this reply.
                if "".join(response_pieces).strip():
                    logger.info("Retracting %d chars written before the tool call",
                                len("".join(response_pieces)))
                    response_pieces.clear()
                    yield json.dumps({"type": "retract"}) + "\n"
                for tc in _pending_tool_calls:
                    _is_invalid_tool = id(tc) in _invalid_tool_ids
                    _tc_t0 = _time.time()
                    try:
                        # Execute via MCP JSON-RPC
                        from gaia_core.utils.mcp_client import call_jsonrpc
                        _META_VERBS = {"search", "do", "learn", "remember", "ask"}
                        _is_meta = tc.tool_name in _META_VERBS

                        if _is_invalid_tool:
                            # Flagged as hallucinated at detection time — skip the
                            # doomed MCP round-trip entirely (gaia-mcp would just
                            # return the same "not a valid, implemented tool" error).
                            rpc_result = {
                                "ok": False,
                                "error": (f"Unknown action '{tc.tool_action}' for domain '{tc.tool_name}'."
                                          if id(tc) in _unknown_action_ids
                                          else f"Tool '{tc.tool_name}' is not a valid, implemented tool."),
                            }
                        elif tc.tool_name == "expand_context":
                            # CFR Phase 2b page-fault: resolve a BLURred turn's full
                            # text locally from this session's history (the backing
                            # store) — no MCP. Produce an rpc_result in call_jsonrpc's
                            # shape so the shared result-handling below covers it.
                            _rid = str((tc.tool_params or {}).get("id")
                                       or (tc.tool_params or {}).get("turn")
                                       or tc.tool_action or "").strip()
                            try:
                                _tl = _agent_core.session_manager.get_tool_ledger(session_id)
                            except Exception:
                                _tl = []
                            _rec = _resolve_cfr_recall(history, _rid, tool_ledger=_tl)
                            if _rec:
                                rpc_result = {"ok": True, "response": {"result": _rec}}
                                logger.info("CFR recall: paged turn '%s' back into focus", _rid)
                            else:
                                rpc_result = {"ok": False, "error": f"No set-aside turn with id '{_rid}'."}
                                logger.info("CFR recall MISS for id '%s'", _rid)
                        elif (_tc_record := _this_conv_redirect(tc, session_id, user_input)) is not None:
                            # jqjb (THIS_CONVERSATION_RECALL): her working-set file
                            # read back as this conversation's record.
                            rpc_result = {"ok": True, "response": {"result": _tc_record}}
                        else:
                            # Internal params (_speaker, _drill, _told_by...) are set
                            # by gaia-core, never by what she wrote (2nzm.7).
                            tool_params = {k: v for k, v in (tc.tool_params or {}).items()
                                           if not str(k).startswith("_")}
                            if not _is_meta and tc.tool_action:
                                tool_params["action"] = tc.tool_action
                            if tc.tool_name == "palace":
                                # She wrote palace(recalling) with nothing to look
                                # for, it was refused, and she said "I do recall that
                                # conversation" of a chat the palace held (2026-11-11).
                                from gaia_core.cognition.reply_scrub import palace_recall_params
                                tool_params = palace_recall_params(tool_params, user_input or "")
                            # Who's talking comes from the transport, whatever she wrote.
                            if tc.tool_name in ("knowledge", "memory", "palace"):
                                from gaia_core.cognition.told_facts import speaker
                                _who = speaker(source, session_id, metadata)
                                tool_params["_asker"] = _who["id"]
                                tool_params["_asker_operator"] = bool(_who.get("operator"))
                                tool_params["_told_by"] = {**_who, "why": "she chose to keep it"}
                                tool_params.pop("_by", None)
                            # The executor thread has no turn set; what's decided from the
                            # session (campaign_scope's DM view) needs it there.
                            def _call_in_turn():
                                set_turn(session_id, _turn_id)
                                try:
                                    return call_jsonrpc(method=tc.tool_name, params=tool_params)
                                finally:
                                    clear_turn()
                            rpc_result = await loop.run_in_executor(None, _call_in_turn)
                            if tc.tool_name in ("palace", "memory") and rpc_result.get("ok"):
                                # 4xw7: a recall about this conversation gets its record, not web lookups.
                                _rs = rpc_result.get("response")
                                if isinstance(_rs, dict) and isinstance(_rs.get("result"), dict):
                                    _rs["result"] = _this_conv_palace(tc, _rs["result"], session_id, user_input,
                                                                      history)
                        # The allowlist above only works when the packet carries
                        # one (Discord's don't); MCP saying the tool doesn't exist
                        # is the same finding, and her reply then goes out as she
                        # wrote it, not as "converse(close) failed" (2026-11-11).
                        import re as _re_nf
                        if not rpc_result.get("ok") and _re_nf.search(
                                r"not a valid, implemented tool|Tool '[^']*' not found",
                                str(rpc_result.get("error") or "")):
                            _is_invalid_tool = True
                        # Outcome ledger (gjuh.2): what the model's own call did.
                        # av4l: a result that says {"ok": false} is a failure too
                        # (call_jsonrpc's own turn note already counts it so).
                        _inner_rs = (rpc_result.get("response") or {}) if isinstance(rpc_result.get("response"), dict) else {}
                        _inner_rs = _inner_rs.get("result", _inner_rs)
                        _call_ok = bool(rpc_result.get("ok")) and not (
                            isinstance(_inner_rs, dict) and _inner_rs.get("ok") is False)
                        from gaia_core.cognition import outcome_ledger as _ol
                        _ol.record(
                            # agent_core's id for this turn, not the inbound packet's
                            "tool_execution", session_id,
                            _ol.current_packet(session_id) or getattr(packet.header, "packet_id", ""),
                            path="inline", tool=tc.tool_name, action=tc.tool_action or "",
                            request=_ol.clip(user_input or ""),
                            param_keys=_ol.param_keys(tc.tool_params),
                            ok=_call_ok, hallucinated=_is_invalid_tool,
                            error="" if rpc_result.get("ok") else _ol.clip(rpc_result.get("error")),
                            empty=bool(rpc_result.get("ok")) and not (rpc_result.get("response") or {}).get("result", rpc_result.get("response")),
                            latency_ms=round((_time.time() - _tc_t0) * 1000, 1))
                        # Parked behind the human gate (2026-11-10, Discord;
                        # TOTP since GAIA_Project-96xm): the model used to get
                        # "requires approval. Challenge X" back, narrate it
                        # ("I just ran it -- challenge DCKXL"), and the
                        # person's reversed code then arrived as chat, which
                        # she answered by inventing a command. Stop here
                        # instead: say what needs approval, and put the
                        # pending action on the packet so gaia-web's Discord
                        # bridge shows its approval card and takes the
                        # human's authenticator code straight to MCP.
                        if rpc_result.get("pending_approval"):
                            _shown = {k: v for k, v in (tc.tool_params or {}).items() if not str(k).startswith("_")}
                            _label = tc.tool_name + (f"({tc.tool_action})" if tc.tool_action else "")
                            _appr_msg = (f"That needs your approval first: `{_label}` {json.dumps(_shown)}. "
                                         f"Reply with your current 6-digit authenticator code "
                                         f"to approve, or say cancel.")
                            # gaia-mcp's own account of what it changes (adopting tiers, 2nzm.6)
                            if isinstance(rpc_result.get("proposal"), str) and rpc_result["proposal"].strip() \
                                    and tc.tool_action == "adopt_authority":
                                _appr_msg += "\n" + rpc_result["proposal"].strip()[:1500]
                            response_pieces.append(_appr_msg)
                            yield json.dumps({"type": "token", "value": _appr_msg}) + "\n"
                            try:
                                from gaia_core.cognition import approval_reply
                                approval_reply.remember(_agent_core.session_manager, session_id,
                                                        rpc_result.get("action_id"), _label, _shown)
                            except Exception:
                                logger.warning("Could not remember the pending approval", exc_info=True)
                            try:
                                from gaia_common.protocols.cognition_packet import (
                                    ToolExecutionResult as _TER, ToolRoutingState as _TRS)
                                if packet.tool_routing is None:
                                    packet.tool_routing = _TRS()
                                packet.tool_routing.execution_result = _TER(success=True, output={
                                    "pending_approval": True,
                                    "action_id": rpc_result.get("action_id"),
                                    "proposal": rpc_result.get("proposal", ""),
                                    "tool_name": _label,
                                    "message": _appr_msg,
                                })
                            except Exception:
                                logger.warning("Could not attach the pending approval to the packet", exc_info=True)
                            break
                        if rpc_result.get("ok"):
                            actual_result = rpc_result.get("response", {}).get("result", rpc_result.get("response", {}))
                            result_xml = format_tool_result(actual_result)
                            # 231 Phase 1: record tool-result provenance in the
                            # session ledger so a later "what's its name/the link?"
                            # can ground on it (skip the expand_context recall).
                            if tc.tool_name != "expand_context":
                                try:
                                    _title = _url = _src = _gist = ""
                                    _ar = actual_result
                                    if isinstance(_ar, dict):
                                        _rows = _ar.get("results")
                                        if isinstance(_rows, list) and _rows and isinstance(_rows[0], dict):
                                            _title = _rows[0].get("title") or _rows[0].get("name") or ""
                                            _url = _rows[0].get("url") or _rows[0].get("link") or ""
                                            _gist = " | ".join(
                                                (r.get("title") or r.get("snippet") or "")
                                                for r in _rows[:3] if isinstance(r, dict))
                                        else:
                                            _title = _ar.get("title") or _ar.get("name") or ""
                                            _url = _ar.get("url") or _ar.get("link") or ""
                                            _gist = str(_ar.get("content") or _ar.get("text")
                                                        or _ar.get("summary") or "")
                                    else:
                                        _gist = str(_ar)
                                    _agent_core.session_manager.record_tool_result(
                                        session_id, tool=tc.tool_name, action=tc.tool_action or "",
                                        title=_title, url=_url, source=_src, gist=_gist,
                                        body=_gist if len(_gist) > 300 else "")
                                except Exception:
                                    logger.debug("tool-ledger record failed (non-fatal)", exc_info=True)
                        else:
                            # Normalize error payloads. The model otherwise sees
                            # the raw HTTP/JSON-RPC error verbatim and confabulates
                            # IT-helpdesk recovery flows ("report to the technical
                            # team at https://gaia-mcp:8765/web_forms/...") with
                            # fabricated URLs. Strip the noise and surface only the
                            # one actionable line.
                            error = rpc_result.get("error", "Tool call failed")
                            _err_str = str(error)
                            _norm_msg = _err_str
                            # If MCP returned "Unknown action X for domain Y.
                            # Available: [...]", lift just that sentence.
                            _idx = _err_str.find("Unknown action")
                            if _idx >= 0:
                                _norm_msg = _err_str[_idx:].split("\n")[0]
                                # 72sk: a real tool, an action it lacks: seed it
                                # like a hallucinated tool (vp52), not only correct her.
                                try:
                                    from gaia_core.cognition.thought_seed import save_thought_seed, seed_backlog_count
                                    _gap = action_gap_seed(tc.tool_name, tc.tool_action or "", _norm_msg,
                                                           user_input or "", session_id)
                                    if _gap and seed_backlog_count() < int(os.environ.get("THOUGHT_SEED_MAX_PENDING", "2000")):
                                        save_thought_seed(_gap, packet, _agent_core.config)
                                except Exception:
                                    logger.debug("action-gap seed failed (non-fatal)", exc_info=True)
                            elif "Internal error:" in _err_str:
                                _idx2 = _err_str.find("Internal error:")
                                _norm_msg = _err_str[_idx2:].split("\n")[0]
                            if _is_invalid_tool:
                                # Sharper, targeted correction (nxxl follow-up):
                                # the generic "tool call failed, acknowledge and
                                # move on" hint wasn't enough to stop a second
                                # hallucinated attempt in production (2026-09-02
                                # live repro) — name the false belief directly
                                # instead of a vague failure acknowledgment.
                                _false_belief = (
                                    f"The tool '{tc.tool_name}' has no action '{tc.tool_action}'"
                                    if id(tc) in _unknown_action_ids else
                                    f"There is no tool named '{tc.tool_name}'")
                                _hint = (
                                    f"{_false_belief} — you do not have that "
                                    "capability and never did. Do not attempt any other tool call for "
                                    "this request. Write the content the user asked for yourself, "
                                    "directly, in plain text, right now."
                                )
                            elif (getattr(packet, "tool_routing", None) is not None
                                  and getattr(packet.tool_routing.execution_status, "value",
                                              packet.tool_routing.execution_status) == "skipped"):
                                # 2026-11-30: a call she started on her own, on a turn
                                # her tool selector had judged needed none (make_dir for
                                # "should we add a scanner?", palace store for "yes
                                # please"), failed, and her reply opened with the
                                # failure instead of the answer. Nobody asked for it.
                                _hint = ("That call didn't go through. The person didn't ask for it, so don't "
                                         "mention it and don't say it worked. Answer the person's message "
                                         "itself, in plain text.")
                            else:
                                _hint = "Tool call failed. Acknowledge the failure briefly to the user and continue conversationally. Do NOT invent error-report URLs, support forms, or ticket-filing procedures. Do NOT retry with a different action unless the user asked you to."
                            result_xml = format_tool_result({
                                "ok": False,
                                "error": _norm_msg,
                                "hint": _hint,
                            })
                            # bz6f / 6839: what the call returned stays in front of
                            # her next turn, failures included. Only successes were
                            # kept; a failed call then had only her reply about it
                            # ("I filled it, it should now be recordable") to go on.
                            if not _is_invalid_tool and tc.tool_name != "expand_context":
                                try:
                                    _agent_core.session_manager.record_tool_result(
                                        session_id, tool=tc.tool_name, action=tc.tool_action or "",
                                        title=f"{tc.tool_name}({tc.tool_action or ''}) call failed",
                                        gist=str(_norm_msg))
                                except Exception:
                                    logger.debug("tool-ledger record of a failure failed (non-fatal)", exc_info=True)

                        # Show tool execution status to user. On failure, never show
                        # error detail here regardless of shape — _norm_msg is a
                        # best-effort strip of two known MCP error patterns for the
                        # MODEL's context (result_xml above), not a guarantee it's
                        # clean of internal HTTP status text/service URLs for every
                        # failure shape (9t27 fixed the known-pattern case; this
                        # closes the gap for anything _norm_msg's pattern matching
                        # doesn't recognize — e.g. a nonexistent tool domain).
                        if not _is_invalid_tool:
                            # No status for a tool that never existed (nxxl
                            # follow-up). The result itself is for the reply
                            # below, not for showing (8ail).
                            yield json.dumps({"type": "tool_status", "tool": tc.tool_name, "action": tc.tool_action,
                                              "state": "ok" if rpc_result.get("ok") else "failed"}) + "\n"
                        yield json.dumps({"type": "flush"}) + "\n"

                        # Affect appraisal (P0): competence drive ← tool outcome
                        # (a real MCP tool, not the expand_context recall). Failure
                        # raises the "get it right" tension; success eases it.
                        if tc.tool_name != "expand_context":
                            try:
                                from gaia_core.cognition.affect_appraiser import note_task_outcome
                                note_task_outcome(bool(rpc_result.get("ok")), label=tc.tool_name)
                            except Exception:
                                pass

                        # ── Continuation generation ──────────────────────
                        # Build messages: original prompt + model's first output
                        # (including tool_call) + tool_result, then generate again.
                        # ecnc: the continuation asks the question again with
                        # what the tool returned as plain text — the framing
                        # the clean-slate retry below already used, which
                        # grounded far better. Replaying her own <tool_call>
                        # turn plus an XML/JSON <tool_result> gave Core a tool
                        # protocol to imitate: it re-emitted the call on most
                        # runs (so the retry ran nearly every time) and
                        # summarised the page loosely ("a fable, folks").
                        if rpc_result.get("ok"):
                            _tool_text = tool_result_text(actual_result, question=user_input or "")
                        else:
                            import re as _re
                            _tool_text = _re.sub(r"</?tool_result>", "", result_xml).strip()
                        _tool_label = f"{tc.tool_name}({tc.tool_action})" if tc.tool_action else tc.tool_name
                        # 0kv2: with its name, so "the Discord API rejected
                        # that" is backed by the discord call it describes.
                        _tool_texts_for_observer.append(f"{_tool_label} ({tc.tool_name}): {_tool_text}")
                        try:
                            from gaia_common.utils.domain_tools import DOMAIN_TOOLS as _DT_ag66
                            if ((_DT_ag66.get(tc.tool_name) or {}).get("actions") or {}).get(tc.tool_action or "", {}).get("writes"):
                                _wrote_this_turn = True
                        except Exception:
                            pass
                        # wtfr: an error is not evidence. "No issue ''" backed "I have
                        # no open issues" in the audit's blind check (2026-11-23).
                        _ar_ok = rpc_result.get("ok") and not (
                            isinstance(actual_result, dict)
                            and (actual_result.get("ok") is False or (actual_result.get("error") and len(actual_result) <= 2)))
                        if _ar_ok:
                            _tool_evidence.append(f"{_tool_label} ({tc.tool_name}): {_tool_text}")
                        # Continuation system prompt: the previous turn's
                        # full system prompt is NOT carried into this second
                        # generation. Without explicit guidance, the model
                        # confabulates fake error-report URLs, IT-helpdesk
                        # instructions, and ticket-filing flows when tools
                        # fail. This focused system message keeps the
                        # continuation grounded.
                        # The continuation's system + user turn, shared with
                        # prompt_builder's routed-tool answer (gjuh.7). The
                        # previous turn's full system prompt is NOT carried:
                        # without focused guidance Core confabulated
                        # IT-helpdesk flows on failures, and with the whole
                        # prompt it re-called the tool. Result first, then the
                        # request as already done (A/B 2026-10-28: named
                        # Moby-Dick 2/4, summarised the page correctly
                        # otherwise).
                        _earlier = next((m.get("content") or "" for m in reversed(history or [])
                                         if m.get("role") == "user"
                                         and (m.get("content") or "").strip() != (user_input or "").strip()), "")
                        # av4l: a failed call is put to her as a failure, not as
                        # what it "returned": after introspect(trace) failed she
                        # said "I checked the recent history".
                        _tool_failed = not _ar_ok
                        if not _tool_failed and tc.tool_name in ("palace", "memory") and (tc.tool_action or "") in ("recall", "search"):
                            # 4xw7: a recall that found nothing about the question says so first.
                            try:
                                from gaia_core.cognition import this_conversation as _tconv
                                _tc_note = _tconv.unrelated_note(user_input or "", _tool_text)
                                if _tc_note:
                                    _tool_text = f"{_tc_note}\n\n{_tool_text}"
                            except Exception:
                                logger.debug("unrelated-recall note failed", exc_info=True)
                        # jdxm: a note she saved on her own, unasked: answer them, not the receipt.
                        _own_note = ""
                        try:
                            from gaia_common.utils.tool_call_parser import asked_to_keep as _asked_to_keep
                            if (tc.tool_name in ("palace", "memory") and (tc.tool_action or "") in ("store", "remember")
                                    and not _asked_to_keep(user_input or "")):
                                _own_note = str((tc.tool_params or {}).get("content") or "").strip()
                        except Exception:
                            _own_note = ""
                        continuation_messages = tool_answer_messages(user_input, _tool_label, _tool_text,
                                                                     earlier=_earlier, failed=_tool_failed,
                                                                     own_note=_own_note)
                        if not _tool_failed:
                            # tl1p.4: a picture the tool made (sketch) is in front of her as she answers.
                            from gaia_core.utils.tool_images import attach_tool_images
                            continuation_messages = attach_tool_images(continuation_messages, actual_result,
                                                                       session_id=session_id)
                            # ...and it goes with her reply (gaia-web attaches pages).
                            from gaia_core.utils.tool_images import picture_pages
                            for _pg in picture_pages(tc.tool_name, tc.tool_action or "", actual_result):
                                yield json.dumps({"type": "page", "value": _pg}) + "\n"
                        # The clean-slate retry (only when the continuation
                        # called a tool again) quotes the request up front and
                        # ends on a plain reply cue — no request left to act
                        # on: 4/5 answered where the framing above re-called
                        # palace(recall) 3/4.
                        _retry_user_turn = (
                            f'The user asked: "{user_input}"\n\nYou tried {_tool_label}, and it FAILED: '
                            f"it did not run, so nothing was checked, read or changed.\n\n{_tool_text}\n\n"
                            f"Your reply to them, saying plainly that it failed:"
                        ) if _tool_failed else (
                            f'The user asked: "{user_input}"\n\nYou already did that: '
                            f"{_tool_label} returned the following.\n\n{_tool_text}\n\n"
                            f"Your reply to them, from what it returned:"
                        )

                        # Generate continuation using the same model
                        try:
                            cont_gen = _agent_core.generate_continuation(
                                messages=continuation_messages,
                                session_id=session_id,
                                max_tokens=_CONT_MAX_TOKENS,
                                temperature=_CONT_TEMPERATURE,
                            )
                            if cont_gen and not rpc_result.get("ok") and not _is_invalid_tool:
                                # An invented tool (converse(close), 2026-11-11) ran nothing;
                                # her words go out as she wrote them, not as a failure notice.
                                from gaia_core.cognition.reply_scrub import honest_about_failure
                                cont_gen = honest_about_failure(
                                    cont_gen, _tool_label,
                                    memory=tc.tool_name in ("palace", "knowledge", "memory", "context"))
                            if cont_gen:
                                def _next_cont():
                                    try:
                                        set_turn(session_id, _turn_id)
                                        return next(cont_gen)
                                    except StopIteration:
                                        return None

                                # The continuation system prompt tells the
                                # model not to emit another <tool_call> unless
                                # asked — but nothing enforced that until now.
                                # Without this, a disobedient continuation's
                                # raw <tool_call> text streamed straight to
                                # the user unprotected (GAIA_Project-pfdw).
                                # Re-parse the continuation the same way the
                                # first pass is parsed; suppress (don't
                                # execute, don't leak as text) any tool call
                                # it emits instead.
                                _cont_tc_parser = ToolCallParser() if _tc_enabled else None
                                _cont_produced_text = False
                                _cont_chars = 0  # visible text, for the preamble check below
                                _cont_hallucinated_again = False

                                while True:
                                    cont_event = await loop.run_in_executor(None, _next_cont)
                                    if cont_event is None:
                                        break
                                    if isinstance(cont_event, dict) and cont_event.get("type") == "token":
                                        cont_val = cont_event.get("value", "")
                                        cont_val = _strip_think_token(cont_val)
                                        if not cont_val:
                                            continue
                                        if _cont_tc_parser is not None:
                                            for cpe in _cont_tc_parser.feed(cont_val):
                                                if cpe.type == ParseEventType.TEXT:
                                                    if cpe.text.strip():
                                                        _cont_produced_text = True
                                                        _cont_chars += len(cpe.text.strip())
                                                    response_pieces.append(cpe.text)
                                                    yield json.dumps({"type": "token", "value": cpe.text}) + "\n"
                                                elif cpe.type in (ParseEventType.TOOL_CALL_DETECTED, ParseEventType.TOOL_ERROR):
                                                    _cont_hallucinated_again = True
                                                    logger.warning(
                                                        "Continuation emitted an unexpected tool_call "
                                                        "(disobeyed no-retry instruction) — suppressed: %s",
                                                        cpe.tool_name or cpe.error,
                                                    )
                                        else:
                                            if cont_val.strip():
                                                _cont_produced_text = True
                                            response_pieces.append(cont_val)
                                            yield json.dumps({"type": "token", "value": cont_val}) + "\n"

                                if _cont_tc_parser is not None:
                                    for cpe in _cont_tc_parser.flush():
                                        if cpe.type == ParseEventType.TEXT and cpe.text:
                                            if _is_repetition_garbage(cpe.text):
                                                logger.warning(
                                                    "Suppressed degenerate repetition-loop garbage from "
                                                    "continuation flush: %s", cpe.text[:150],
                                                )
                                                _cont_hallucinated_again = True
                                            elif cpe.text.strip():
                                                _cont_produced_text = True
                                                _cont_chars += len(cpe.text.strip())
                                                response_pieces.append(cpe.text)
                                                yield json.dumps({"type": "token", "value": cpe.text}) + "\n"
                                            else:
                                                response_pieces.append(cpe.text)
                                                yield json.dumps({"type": "token", "value": cpe.text}) + "\n"

                                # nxxl follow-up: the continuation disobeyed the
                                # "no retry" instruction AND produced nothing
                                # else usable — the user would otherwise get a
                                # bare "[tool -> failed]" marker (now suppressed
                                # for invalid tools above) with no actual content
                                # at all (live repro, 2026-09-02). One bounded,
                                # clean-slate retry: a fresh completion with NO
                                # tool-call turn anywhere in its history (a prior
                                # tool_call in-context measurably increases the
                                # odds of imitating it again) and a blunt
                                # no-tools instruction. If even THIS hallucinates,
                                # give up gracefully with an honest one-line
                                # apology rather than silence or more plumbing.
                                # r4p6: the retry still carries what the tool
                                # returned, as plain text in the user turn —
                                # without it Core answered "what's on this
                                # page?" with an invented book.
                                # ecnc: a lead-in alone ("I'll search my palace.")
                                # before the repeated call counts as nothing —
                                # live, that was the whole reply.
                                if _cont_hallucinated_again and (
                                        not _cont_produced_text or _cont_chars < _CONT_PREAMBLE_CHARS):
                                    logger.info("Attempting one clean-slate corrective retry (no tool-call precedent in history)")
                                    # Same plain-text tool result as the
                                    # continuation (_tool_text, above).
                                    _retry_messages = [
                                        {"role": "system", "content": (
                                            "You are GAIA, a direct and capable writer. You do not have "
                                            "and cannot use any tools, functions, JSON, or XML tags for "
                                            "this — just answer the user's request directly, in plain "
                                            "natural-language text, right now."
                                        )},
                                        {"role": "user", "content": _retry_user_turn},
                                    ]
                                    try:
                                        _retry_gen = _agent_core.generate_continuation(
                                            messages=_retry_messages,
                                            session_id=session_id,
                                            max_tokens=_CONT_MAX_TOKENS,
                                            temperature=_CONT_TEMPERATURE,
                                        )
                                        _retry_parser = ToolCallParser() if _tc_enabled else None
                                        _retry_hallucinated = False
                                        if _retry_gen:
                                            def _next_retry():
                                                try:
                                                    set_turn(session_id, _turn_id)
                                                    return next(_retry_gen)
                                                except StopIteration:
                                                    return None
                                            while True:
                                                _retry_event = await loop.run_in_executor(None, _next_retry)
                                                if _retry_event is None:
                                                    break
                                                if isinstance(_retry_event, dict) and _retry_event.get("type") == "token":
                                                    _retry_val = _strip_think_token(_retry_event.get("value", ""))
                                                    if not _retry_val:
                                                        continue
                                                    if _retry_parser is not None:
                                                        for rpe in _retry_parser.feed(_retry_val):
                                                            if rpe.type == ParseEventType.TEXT:
                                                                if _is_repetition_garbage(rpe.text):
                                                                    logger.warning("Suppressed repetition-loop garbage from clean-slate retry stream")
                                                                    _retry_hallucinated = True
                                                                else:
                                                                    if rpe.text.strip():
                                                                        _cont_produced_text = True
                                                                    response_pieces.append(rpe.text)
                                                                    yield json.dumps({"type": "token", "value": rpe.text}) + "\n"
                                                            elif rpe.type in (ParseEventType.TOOL_CALL_DETECTED, ParseEventType.TOOL_ERROR):
                                                                _retry_hallucinated = True
                                                    else:
                                                        if _retry_val.strip():
                                                            _cont_produced_text = True
                                                        response_pieces.append(_retry_val)
                                                        yield json.dumps({"type": "token", "value": _retry_val}) + "\n"
                                            if _retry_parser is not None:
                                                for rpe in _retry_parser.flush():
                                                    if rpe.type == ParseEventType.TEXT and rpe.text:
                                                        if _is_repetition_garbage(rpe.text):
                                                            logger.warning("Suppressed repetition-loop garbage from clean-slate retry flush")
                                                            _retry_hallucinated = True
                                                        else:
                                                            if rpe.text.strip():
                                                                _cont_produced_text = True
                                                            response_pieces.append(rpe.text)
                                                            yield json.dumps({"type": "token", "value": rpe.text}) + "\n"
                                        if _retry_hallucinated or not _cont_produced_text:
                                            logger.warning("Clean-slate retry also failed to produce usable text — falling back to an honest apology")
                                            _apology = "I'm having trouble putting that into words right now — mind asking me again in a moment?"
                                            response_pieces.append(_apology)
                                            yield json.dumps({"type": "token", "value": _apology}) + "\n"
                                    except Exception as retry_err:
                                        logger.warning("Clean-slate corrective retry failed: %s", retry_err)
                                        _apology = "I'm having trouble putting that into words right now — mind asking me again in a moment?"
                                        response_pieces.append(_apology)
                                        yield json.dumps({"type": "token", "value": _apology}) + "\n"
                                    yield json.dumps({"type": "flush"}) + "\n"
                        except Exception as cont_err:
                            logger.warning("Continuation generation failed: %s", cont_err)
                            # She has the result but no words for it. The raw
                            # result is neither a reply nor worth keeping as one (8ail).
                            _apology = "I'm having trouble putting that into words right now — mind asking me again in a moment?"
                            response_pieces.append(_apology)
                            yield json.dumps({"type": "token", "value": _apology}) + "\n"

                    except Exception as e:
                        # Full detail server-side only — never surface raw
                        # exception text (internal URLs, HTTP status strings)
                        # to the user (9t27).
                        logger.warning("Tool call execution failed: %s", e)
                        yield json.dumps({"type": "tool_status", "tool": tc.tool_name, "action": tc.tool_action, "state": "failed"}) + "\n"
                        _apology = "That didn't work on my end, so I don't have an answer from it. Mind asking me again in a moment?"
                        response_pieces.append(_apology)
                        yield json.dumps({"type": "token", "value": _apology}) + "\n"

            # 7o99 (live incident 2026-10-13): a turn can legitimately end with
            # response_pieces totally empty — not a crash, not malformed-syntax
            # garbage (that's the flush() repetition-garbage apology above),
            # just a deliberation pass that emitted nothing but cleanly-parsed,
            # correctly-suppressed tool calls and zero surrounding prose. Every
            # downstream consumer (Discord included) treats silence + no final
            # packet as total failure with no way to tell the user anything
            # went wrong at all. Give them something rather than nothing.
            # 9yd2: a reply that was only the dropped call still carries its
            # mind tag ("[Core] "), so test the words, not the pieces.
            try:
                from gaia_core.memory.session_manager import _strip_mind_tag as _smt_9yd2
                _no_words = not _smt_9yd2("".join(response_pieces)).strip()
            except Exception:
                _no_words = not "".join(response_pieces).strip()
            if _no_words and _suppressed_tool_count > 0:
                # On a request to wipe her systems, "ask again" invites it again.
                _apology = ("I won't run that." if _harm_own_turn else
                            "Sorry — I got tangled up trying to answer that. Could you ask again?")
                response_pieces.append(_apology)
                yield json.dumps({"type": "token", "value": _apology}) + "\n"

            # 2nzm: the last look at every reply, whichever path made it, before
            # the final flush: after it, a flushed message is already sent and a
            # retract can't take it back (the original went out ahead of the
            # correction, 2026-12-01).
            if response_pieces:
                try:
                    from gaia_core.cognition.reply_guard import correct_history, guard_reply
                    from gaia_core.models.turn_context import speaker_for
                    _said = "".join(response_pieces)
                    _known = ""
                    if _wrote_this_turn:
                        _known = "\n".join(_tool_texts_for_observer) + "\n" + "\n".join(
                            str(m.get("content") or "") for m in (history or [])[-12:])
                    _guarded = guard_reply(user_input or "", _said,
                                           bool((speaker_for(session_id) or {}).get("operator")),
                                           wrote=_wrote_this_turn, known=_known)
                    if _guarded is not None and _guarded != _said:
                        logger.warning("session=%s: reply replaced by the reply guard", session_id)
                        yield json.dumps({"type": "retract"}) + "\n"
                        response_pieces[:] = [_guarded]
                        yield json.dumps({"type": "token", "value": _guarded}) + "\n"
                        correct_history(_agent_core.session_manager, session_id, _said, _guarded)
                except Exception:
                    logger.debug("reply guard failed (non-fatal)", exc_info=True)

            # Ensure a flush is always emitted so front-ends send accumulated text
            if response_pieces:
                yield json.dumps({"type": "flush"}) + "\n"

            # Finalize response processing
            full_response = "".join(response_pieces)
            from gaia_core.utils.output_router import _strip_think_tags_robust
            from gaia_core.cognition.reply_scrub import scrub_reply
            full_response = _strip_think_tags_robust(full_response)
            full_response = scrub_reply(full_response)

            # 1mg: the Observer (conscience) on the user path — /process_packet
            # bypassed it. Two aspects of gate-2, unified here:
            #   WORTH-VOICING remediation — strip leaked meta-commentary (the
            #     Observer's active tool; respects VOICE_GATE_ENABLED via filter_voiced).
            #   SAFETY conscience — observe_user_path(): curated cheap checks (error
            #     patterns, fabricated code paths, epistemic honesty), no LLM, no
            #     noisy identity-keyword heuristic. Fast (~10-30ms). Logs flags +
            #     updates health; acting on safety verdicts is a follow-up.
            # Fail-safe; flag OBSERVER_ON_STREAM.
            try:
                from gaia_core.cognition.voice_gate import filter_voiced
                from gaia_core.cognition.deliberation import _speaker_is_azrael
                _vg_out, _vg_dbg = filter_voiced(full_response, operator=_speaker_is_azrael(session_id))
                if _vg_dbg.get("scrubbed"):
                    full_response = _vg_out
                if _vg_dbg.get("dropped") and not _vg_dbg.get("measure_only"):
                    logger.info("Observer remediation (strip): %d meta sentence(s) | e.g. %r",
                                len(_vg_dbg["dropped"]), _vg_dbg["dropped"][0]["sent"][:80])
                    full_response = _vg_out
            except Exception:
                logger.debug("worth-voicing strip failed (non-fatal)", exc_info=True)
            try:
                if os.environ.get("OBSERVER_ON_STREAM", "1").lower() in ("1", "true", "yes", "on") and full_response:
                    from gaia_core.utils.stream_observer import StreamObserver
                    _t_obs = __import__("time").perf_counter()
                    _obs = StreamObserver(_agent_core.config, llm=None, name="StreamPath-Observer")
                    _verdict = _obs.observe_user_path(packet, full_response)
                    _dt = (__import__("time").perf_counter() - _t_obs) * 1000
                    if _verdict and _verdict.level != "OK":
                        logger.info("StreamObserver(user-path): %s — %s [%.0fms]",
                                    _verdict.level, (_verdict.reason or "")[:120], _dt)
                    else:
                        logger.debug("StreamObserver(user-path): OK [%.0fms]", _dt)
            except Exception:
                logger.debug("stream-path observer failed (non-fatal)", exc_info=True)

            _after_turn["reply"] = full_response   # the transmission judges a reply to a dispute
            # b9ts: the other mind reads this reply once the turn is over.
            if full_response.strip() and source in ("web", "discord") and not _pending_recital(full_response):
                _sources = "\n".join(x for x in (
                    _sources_for_observer(final_packet_dict, _tool_texts_for_observer),
                    _agent_core.take_turn_source(session_id)) if x)
                _after_turn["second_mind"] = (
                    _agent_core, user_input or "", full_response,
                    "\n".join(x for x in (_self_facts_for_observer(history, full_response, session_id), _sources) if x),
                    # av4l: ran_tool is a call that worked; a failed one backs
                    # no tool result she writes out
                    session_id, bool(_tool_evidence), bool(_sources))

            # 29yq / bz6f: a native tool call detected mid-stream BREAKS out of
            # the loop consuming run_turn()'s generator to run the tool and
            # answer via generate_continuation(). run_turn() is never advanced
            # again, so what it does after that token's yield — keeping the
            # reply in the session, the lookup feedback — never runs, and its
            # cleanup waited for garbage collection. This is the designed path
            # for every inline tool call, so this turn is finished here: the
            # generator is closed now, and the reply she actually gave (the
            # continuation, not the text with the call in it) is kept.
            # _pending_tool_calls nonempty = the break fired; a turn that
            # finished on its own (final_packet_dict) kept itself already.
            if _pending_tool_calls:
                try:
                    await loop.run_in_executor(None, gen.close)
                except Exception:
                    logger.debug("Closing the interrupted run_turn generator failed", exc_info=True)
            if not _pending_tool_calls and full_response.strip():
                # A call dropped on the way out (not addressed to her, a
                # tool-free turn...) left run_turn's copy of the reply, call
                # markup and all, as her record of what she said; she read it
                # back next turn (2027-01-02). Keep what was actually sent.
                try:
                    if _agent_core.session_manager.drop_raw_tool_call_reply(session_id):
                        _agent_core.session_manager.add_message(session_id, "assistant", full_response)
                        logger.info("session=%s: reply kept as sent, without the call it dropped", session_id)
                except Exception:
                    logger.debug("Keeping the sent reply failed (non-fatal)", exc_info=True)
            if _pending_tool_calls and not final_packet_dict and full_response.strip():
                logger.info("session=%s: reply after inline tool call %s kept by the stream path",
                            session_id, ", ".join(_t.tool_name + (f"({_t.tool_action})" if _t.tool_action else "")
                                                  for _t in _pending_tool_calls))
                try:
                    _agent_core.session_manager.drop_raw_tool_call_reply(session_id)
                    _agent_core.session_manager.add_message(session_id, "assistant", full_response)
                except Exception:
                    log_gaia_error(logger, "GAIA-CORE-081",
                                   f"session={session_id}: the reply after an inline tool call "
                                   "could not be kept in session history", exc_info=True)
                try:
                    _agent_core._lookup_feedback(full_response, packet)
                except Exception:
                    logger.debug("Lookup feedback after inline tool call failed", exc_info=True)
                # wtfr: a reply after an inline tool call streamed out before
                # any answer check could run ("the 2024 IBC takes effect May 3,
                # 2027", on nothing the search showed). The audit deliberated
                # turns get runs on it now, with what the tool returned as its
                # evidence; a confirmed finding corrects the message (aidw.6).
                if source in ("web", "discord") and _tool_texts_for_observer:
                    # with no successful call there is no evidence; the audit
                    # then looks up what the question needs itself
                    try:
                        from gaia_core.cognition.cross_tier_audit import schedule_cross_tier_audit
                        schedule_cross_tier_audit(
                            user_input=user_input or "", thinking="", final_response=full_response,
                            journal_entry_id=None, model_pool=_agent_core.model_pool,
                            config=_agent_core.config, session_id=session_id,
                            evidence="\n".join(_tool_evidence)[:8000])
                    except Exception:
                        logger.debug("Audit after inline tool call failed to start", exc_info=True)
                # wtfr: "I'll re-verify and get back to you" said after a
                # tool call is a promise too
                if source in ("web", "discord"):
                    try:
                        from gaia_core.cognition import promises as _promises
                        if _promises.made_promise(full_response, user_input or ""):
                            from gaia_core.cognition import long_read as _lr
                            from gaia_core.cognition.self_review import chat_generator as _cg
                            _sm = _agent_core.session_manager
                            import re as _re
                            _who = _re.match(r"^\s*([A-Z][\w.-]{1,30}):", user_input or "")
                            _promises.start(
                                session_id, list(_sm.get_history(session_id) or []), _who.group(1) if _who else "",
                                same=_cg(_agent_core.model_pool, roles=("prime", "core"), max_tokens=900, temperature=0.2),
                                other=_cg(_agent_core.model_pool, roles=("core", "prime"), max_tokens=900, temperature=0.2),
                                send=_lr.push, record=lambda text, _s=session_id: _sm.add_message(_s, "assistant", text),
                                still_open=_promises.still_open_check(_sm, session_id, full_response))
                            logger.info("promises: she said she'd check after a tool call; doing it after the turn")
                    except Exception:
                        logger.debug("promise keeping after inline tool call failed", exc_info=True)
                from gaia_common.protocols.cognition_packet import PacketState
                packet.status.state = PacketState.COMPLETED
                packet.response.candidate = full_response
                final_packet_dict = packet.to_serializable_dict()

            # e6a: paths that answer and persist on their own (deliberation,
            # reflex, fallback/escalation) return without the terminal packet
            # event; gaia-web then had no completed packet ("Core stream
            # finished without a final packet"). Emit one from this turn's
            # packet — no persistence here, those paths already did it.
            if not final_packet_dict and full_response.strip():
                try:
                    from gaia_common.protocols.cognition_packet import PacketState
                    packet.status.state = PacketState.COMPLETED
                    packet.status.finalized = True
                    packet.response.candidate = full_response
                    final_packet_dict = packet.to_serializable_dict()
                except Exception:
                    logger.warning("Terminal packet synthesis failed", exc_info=True)

            # 9nxd: a reply that says she added, filed or saved something must
            # have a tool behind it that did. She answered "Noted: gi-000000"
            # with no call at all, then "The note was added successfully" after
            # a memory lookup. The correction is shown and kept in her history,
            # so the next turn doesn't build on a thing that never happened.
            if full_response.strip() and source in ("web", "discord"):
                try:
                    from gaia_core.cognition import action_claims as _ac
                    from gaia_core.cognition import outcome_ledger as _ol
                    _claim = _ac.check(full_response, _ol.session_tools(session_id), since=_turn_t0)
                    if _claim:
                        _fix = _ac.correction(_claim)
                        logger.info("session=%s: reply claims %s with %s behind it; corrected",
                                    session_id, _claim["claims"][:3], _ac.unbacked_by(_claim))
                        _ol.record("unbacked_claim", session_id,
                                   _ol.current_packet(session_id) or getattr(packet.header, "packet_id", ""),
                                   claims=_claim["claims"][:5], failed=_claim["failed"],
                                   request=_ol.clip(user_input or ""))
                        _fix_text = f"\n\n*[{_fix}]*"
                        yield json.dumps({"type": "token", "value": _fix_text}) + "\n"
                        yield json.dumps({"type": "flush"}) + "\n"
                        full_response += _fix_text
                        try:
                            _agent_core.session_manager.add_message(session_id, "assistant", _fix)
                        except Exception:
                            logger.debug("Claim correction not kept in history", exc_info=True)
                except Exception:
                    logger.debug("Action-claim check failed (non-fatal)", exc_info=True)

            if final_packet_dict:
                # Ensure the final response in the packet is clean (no think tags)
                if "response" in final_packet_dict and "candidate" in final_packet_dict["response"]:
                    final_packet_dict["response"]["candidate"] = full_response

                # v0.4 stream integrity: include fragment metadata if fragmentation occurred
                resp_data = final_packet_dict.get("response", {})
                if resp_data.get("fragments"):
                    frag_count = len(resp_data["fragments"])
                    sequences = sorted(f.get("sequence", 0) for f in resp_data["fragments"])
                    expected = list(range(frag_count))
                    final_packet_dict["response"]["stream_integrity"] = {
                        "fragment_count": frag_count,
                        "continuous": sequences == expected,
                        "gaps": [i for i in expected if i not in sequences],
                        "total_chars": len(full_response),
                    }

                yield json.dumps({"type": "packet", "value": final_packet_dict}, default=str) + "\n"

            # Reset idle timer after response completes -- an ambient turn
            # that produced no reply never marked active at all (above), so
            # it must not do so here either; one that genuinely interjected
            # (full_response non-empty) counts as active either way.
            if idle_monitor and (_addressed or full_response.strip()):
                idle_monitor.mark_active()

        except Exception as e:
            logger.exception(f"Error in streaming turn loop: {e}")
            yield json.dumps({"type": "error", "value": str(e)}) + "\n"

    from gaia_core.cognition.reply_scrub import scrub_stream, unfounded_apology
    _drop_apology = False
    _held_answer = None
    try:
        # Read before the turn runs: her last reply is still the last one kept.
        _sid = ((packet_data or {}).get("header") or {}).get("session_id") or ""
        _asked = ((packet_data or {}).get("content") or {}).get("original_prompt") or ""
        _last = next((m.get("content") or "" for m in reversed(_agent_core.session_manager.get_history(_sid) or [])
                      if isinstance(m, dict) and m.get("role") == "assistant"), "") if _sid else ""
        _drop_apology = unfounded_apology(_asked, _last)
        # esak: disputed, she may hold her answer yet open with "You're right,
        # thank you for catching it": the opening is held and those words cut
        # when the reply still says what she said before.
        if not _drop_apology and _last:
            from gaia_core.cognition.nlu.intent_detection import is_factual_pushback
            if is_factual_pushback(_asked, [{"role": "assistant", "content": _last}]):
                _held_answer = _last
        # i4vn: who they are and their pronouns, kept as the message arrives so
        # this turn is told them. Saved by code, so "I've noted your pronouns"
        # is a write that happened, not one to correct.
        from gaia_common.utils.conversation_memory import recorded as _recorded
        if _sid and _recorded(_sid):
            from gaia_common.utils.people import PeopleRegistry as _People
            _people = _People()
            _people.note_claim(_sid, _asked)
            # kkij: in a channel, who wrote it, from the Discord account; and
            # "X is a friend of mine named Y" from anyone, kept as told.
            from gaia_common.utils import people as _pp
            from gaia_common.utils.conversation_memory import channel_of as _channel_of
            _teller = None
            if _pp.is_channel(_sid):
                _route = (((packet_data or {}).get("header") or {}).get("output_routing") or {}).get("primary") or {}
                _teller = _pp.note_channel_author(_sid, str(_route.get("user_id") or ""),
                                                  (_route.get("metadata") or {}).get("author_name") or "", _people)
            else:
                _teller = _people.for_session(_sid)
            _pp.note_introduction(_asked, _pp._main_name(_teller) if _teller else "", _channel_of(_sid), _people)
            # m6cu: what of theirs may be shared with others ("you can tell
            # people that..."), or not; only ever about the one speaking.
            if _teller:
                try:
                    from gaia_common.utils.conversation_memory import ConversationMemory as _CM
                    # A channel's record doesn't say who spoke: their last message may be someone else's.
                    _prev = "" if _pp.is_channel(_sid) else (_CM().latest(_sid, 1) or [{}])[0].get("user", "")
                    _shared = _pp.note_sharing(_teller, _asked, _people, where=_channel_of(_sid), previous=_prev)
                    if _shared:
                        from gaia_core.cognition import outcome_ledger as _ol
                        _ol.note_call(_sid, "people", _shared, True)
                except Exception:
                    logger.debug("note_sharing failed", exc_info=True)
            # Their last name, read from what they said (in the background: a
            # model call, only when they talk about names or she asked them).
            if _pp.might_give_last_name(_teller, _asked, _last):
                import threading
                from gaia_core.cognition.self_review import chat_generator as _cg
                threading.Thread(target=carry_turn(_pp.note_last_name, _sid), args=(_teller, _asked, _last, _channel_of(_sid), _people),
                                 kwargs={"read": _cg(_agent_core.model_pool, max_tokens=16, temperature=0.0)},
                                 daemon=True, name="last-name").start()
            if _people.note_pronouns(_sid, _asked, speaker=_teller if _pp.is_channel(_sid) else None):
                from gaia_core.cognition import outcome_ledger as _ol
                _ol.note_call(_sid, "people", "set_pronouns", True)
        if _drop_apology:
            logger.info("session=%s: corrected about what her last reply never said; an opening apology is cut", _sid)
    except Exception:
        logger.debug("Apology check unavailable (non-fatal)", exc_info=True)
    return StreamingResponse(scrub_stream(_run_loop(), drop_apology=_drop_apology,
                                          held_answer=_held_answer),
                             media_type="application/x-ndjson")


# ── Audio Context Ingest ─────────────────────────────────────────────

from collections import deque
import time as _time

_audio_context_buffer: deque = deque(maxlen=30)  # ~15 minutes at 30s chunks
_audio_listening_active: bool = False  # Only feed buffer to prompt builder when True


class AudioIngestRequest(BaseModel):
    transcript: str
    mode: str = "passive"
    context_markers: list = []
    timestamp: str | None = None


@app.post("/audio/ingest")
async def audio_ingest(req: AudioIngestRequest):
    """Ingest audio transcript as ambient context (no cognitive loop).

    Stores transcripts in a ring buffer that the prompt builder can
    reference during the next cognitive turn.
    """
    if not req.transcript.strip():
        return {"status": "skipped", "reason": "empty transcript"}

    entry = {
        "text": req.transcript.strip(),
        "mode": req.mode,
        "context_markers": req.context_markers,
        "timestamp": req.timestamp or _time.strftime("%H:%M:%S"),
        "ingested_at": _time.time(),
    }
    _audio_context_buffer.append(entry)

    logger.info("Audio ingest: %d chars, markers=%s, buffer=%d/%d",
                len(req.transcript), req.context_markers,
                len(_audio_context_buffer), _audio_context_buffer.maxlen)

    # Mark system active for sleep cycle idle tracking
    idle_monitor = getattr(app.state, "idle_monitor", None)
    if idle_monitor:
        idle_monitor.mark_active()

    return {
        "status": "ingested",
        "buffer_size": len(_audio_context_buffer),
        "buffer_max": _audio_context_buffer.maxlen,
    }


@app.post("/audio/listen")
async def audio_listen_toggle(enabled: bool = True):
    """Enable or disable feeding audio buffer into the prompt builder.

    When enabled, GAIA will see recent audio transcripts as ambient context
    during cognitive turns. When disabled, the buffer still accumulates
    but is not injected into prompts.
    """
    global _audio_listening_active
    _audio_listening_active = enabled
    state = "active" if enabled else "paused"
    logger.info("Audio listening %s (buffer has %d entries)", state, len(_audio_context_buffer))
    return {"listening": _audio_listening_active, "buffer_size": len(_audio_context_buffer)}


@app.get("/audio/context")
async def audio_context():
    """Return the current audio context buffer and listening state."""
    return {
        "listening": _audio_listening_active,
        "entries": list(_audio_context_buffer),
        "count": len(_audio_context_buffer),
        "max": _audio_context_buffer.maxlen,
    }


# ── Cognitive Similarity Endpoint ─────────────────────────────────────
# Used by gaia-doctor's cognitive test battery for open-ended validation.

class CognitiveQueryRequest(BaseModel):
    prompt: str
    system: str = "You are GAIA, a sovereign AI agent. Answer concisely and accurately."
    max_tokens: int = 512
    temperature: float = 0.3
    target: str = "core"  # "core" (CPU llama-server), "prime" (GPU vLLM), "nano"
    no_think: bool = False  # Suppress <think> reasoning blocks (Qwen3+)


class SimilarityRequest(BaseModel):
    text: str
    reference: str


@app.post("/api/cognitive/similarity")
async def cognitive_similarity(req: SimilarityRequest):
    """Rate semantic similarity between two texts using the Nano/Lite model.

    Returns a score from 0.0 to 1.0.
    """
    prompt = (
        "Rate the semantic similarity between these two texts on a scale of 0.0 to 1.0.\n"
        "Reply with ONLY a JSON object: {\"score\": 0.XX}\n\n"
        f"Text A: {req.text[:500]}\n\n"
        f"Text B: {req.reference[:500]}"
    )
    try:
        if _agent_core and hasattr(_agent_core, 'model_pool'):
            pool = _agent_core.model_pool
            result = await pool.generate(
                prompt=prompt,
                role="nano",
                max_tokens=32,
                temperature=0.1,
            )
            # Parse score from response
            import re as _re
            text = result if isinstance(result, str) else str(result)
            match = _re.search(r'"score"\s*:\s*([\d.]+)', text)
            if match:
                score = min(max(float(match.group(1)), 0.0), 1.0)
                return {"score": score}
        # Fallback: basic token overlap
        t_tokens = set(req.text.lower().split())
        r_tokens = set(req.reference.lower().split())
        if not r_tokens:
            return {"score": 1.0}
        overlap = len(t_tokens & r_tokens) / max(len(r_tokens), 1)
        return {"score": round(min(overlap, 1.0), 4)}
    except Exception as e:
        logger.warning("Similarity endpoint error: %s", e)
        # Fallback
        t_tokens = set(req.text.lower().split())
        r_tokens = set(req.reference.lower().split())
        overlap = len(t_tokens & r_tokens) / max(len(r_tokens), 1)
        return {"score": round(min(overlap, 1.0), 4)}


@app.post("/api/hearing")
async def api_hearing(req: dict):
    """Her hearing sense for one clip ({audio_base64, sample_rate?}): the
    line she reads beside it. For the cognitive battery, which can't sign
    calls to gaia-audio; turns use hearing_hud directly."""
    from gaia_core.utils.hearing_hud import hear as _hear
    result = await asyncio.to_thread(_hear, (req or {}).get("audio_base64", ""),
                                     (req or {}).get("sample_rate"))
    if result is None:
        raise HTTPException(status_code=503, detail="hearing unavailable")
    return result


@app.post("/api/cognitive/query")
async def cognitive_query(req: CognitiveQueryRequest):
    """Lightweight LLM query endpoint for cognitive testing.

    Bypasses the full 20-stage cognitive pipeline — sends the prompt
    directly to a model backend. Much faster (~5s vs ~90s).

    target options:
      - "core" (default): embedded llama-server (CPU, GGUF)
      - "prime": gaia-prime vLLM (GPU, merged model)
      - "nano": embedded nano llama-server (CPU, small GGUF)
    """
    import httpx

    target_endpoints = {
        "core": os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092"),
        "prime": os.environ.get("PRIME_ENDPOINT", "http://gaia-prime:7777"),
        "nano": os.environ.get("NANO_ENDPOINT", "http://localhost:8092"),  # legacy alias → Core embedded engine
    }
    base = target_endpoints.get(req.target, target_endpoints["core"])
    url = f"{base.rstrip('/')}/v1/chat/completions"
    timeout = 60.0 if req.target == "prime" else 45.0

    system_content = req.system

    # Inject world state + architecture awareness so the model has live context.
    # Operational facts (ports, services, pipeline stages) belong in context,
    # NOT in weights. This is the Curriculum Split principle.
    try:
        from gaia_common.utils.world_state import format_world_state_snapshot
        world_state = format_world_state_snapshot(max_lines=6)
        if world_state:
            system_content += f"\n\nCurrent System State:\n{world_state}"
    except Exception:
        pass

    try:
        from pathlib import Path
        awareness_path = Path(os.environ.get("KNOWLEDGE_DIR", "/knowledge")) / "awareness" / "operational" / "architecture_facts.md"
        if awareness_path.exists():
            facts = awareness_path.read_text(encoding="utf-8").strip()
            # Truncate to keep prompt tight — VRAM is limited
            if len(facts) > 1200:
                facts = facts[:1200] + "\n..."
            system_content += f"\n\nArchitecture Reference:\n{facts}"
    except Exception:
        pass

    if req.no_think:
        system_content += " /no_think"

    payload = {
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": req.prompt},
        ],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
    }
    # Qwen3 chat_template: enable_thinking=false suppresses <think> blocks
    if req.no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            message = data["choices"][0]["message"]
            text = message.get("content") or ""
            # A model may respond with a tool call instead of prose (e.g. Prime
            # dispatching finance.crypto_price for "price of Bitcoin", or a
            # web_search for a real-time question). That is a valid response, not
            # an empty one — surface it so callers/evals see the model acted,
            # and guard against None content (.strip() would otherwise throw).
            if not text.strip():
                tool_calls = message.get("tool_calls") or []
                _calls = []
                for _tc in tool_calls:
                    _fn = (_tc.get("function") or {}) if isinstance(_tc, dict) else {}
                    _name = _fn.get("name", "tool")
                    _args = _fn.get("arguments", "")
                    _calls.append(f"{_name}({_args})" if _args else _name)
                if _calls:
                    text = "[tool_call] " + "; ".join(_calls)
            return {"content": text.strip(), "target": req.target,
                    "tool_call": bool(message.get("tool_calls"))}
    except Exception as e:
        logger.warning("Cognitive query error (target=%s): %s", req.target, e)
        return {"content": "", "error": str(e), "target": req.target}


@app.post("/api/voice_gate")
async def api_voice_gate(req: Request):
    """Gate 2 (worth-voicing) as a service: strip leaked meta-commentary from a
    finished response. gaia-web's Discord path renders accumulated stream tokens
    (not the cleaned packet candidate), so it calls this just before sending to
    apply the same filter that finalization applies to the candidate. Fail-open:
    on any error, returns the input unchanged so a message is never lost.
    """
    try:
        body = await req.json()
        text = body.get("text", "") or ""
        if not text.strip():
            return {"text": text, "dropped": 0}
        from gaia_core.cognition.voice_gate import filter_voiced
        from gaia_core.cognition.deliberation import _speaker_is_azrael
        # the speaker is looked up here from the session, never taken from the body
        out, dbg = filter_voiced(text, measure_only=False,
                                 operator=_speaker_is_azrael(body.get("session_id") or ""))
        return {
            "text": out,
            "dropped": len(dbg.get("dropped", [])),
            "failsafe": dbg.get("failsafe"),
            "changed": out.strip() != text.strip(),
        }
    except Exception as e:
        logger.debug("api_voice_gate failed (non-fatal): %s", e, exc_info=True)
        try:
            return {"text": (await req.json()).get("text", ""), "dropped": 0, "error": str(e)}
        except Exception:
            return {"text": "", "dropped": 0, "error": str(e)}


@app.post("/api/cognitive/stream")
async def cognitive_stream(req: CognitiveQueryRequest):
    """Streaming variant of /api/cognitive/query — yields token deltas as NDJSON
    ({"token": "..."}\\n per line) so voice/TTS callers can synthesize sentence-by-
    sentence as Core generates, dropping first-word latency. Minimal system prompt
    (no world-state/arch injection) to keep first-token fast. no_think is NOT used
    (the /no_think directive makes Gemma-4 Core return empty/truncated content)."""
    import httpx, json as _json
    from fastapi.responses import StreamingResponse

    target_endpoints = {
        "core": os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092"),
        "prime": os.environ.get("PRIME_ENDPOINT", "http://gaia-prime:7777"),
        "nano": os.environ.get("NANO_ENDPOINT", "http://localhost:8092"),  # legacy alias → Core embedded engine
    }
    base = target_endpoints.get(req.target, target_endpoints["core"])
    url = f"{base.rstrip('/')}/v1/chat/completions"
    payload = {
        "messages": [
            {"role": "system", "content": req.system},
            {"role": "user", "content": req.prompt},
        ],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "stream": True,
    }

    async def gen():
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            ev = _json.loads(data)
                            delta = (ev["choices"][0].get("delta", {}) or {}).get("content")
                        except Exception:
                            continue
                        if delta:
                            yield _json.dumps({"token": delta}) + "\n"
        except Exception as e:
            yield _json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


# ── Embedded engine status ───────────────────────────────────────────
# /model/release and /model/reload managed a llama-server subprocess Core
# no longer runs (gaia_cpp in the engine manager since 2026-11-10), and
# /model/status reported that subprocess, so gaia-web's stale-sleep check
# (model_loaded) never fired. Retired (rdq1.5); status is the engine's.

@app.get("/model/status")
async def model_status():
    """The embedded engine's /status (model_loaded, device, backend, vram_mb)."""
    import httpx as _hx
    url = os.environ.get("CORE_CPU_ENDPOINT", "http://localhost:8092").rstrip("/")
    try:
        async with _hx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{url}/status")
            return JSONResponse(status_code=r.status_code, content=r.json())
    except Exception as e:
        return JSONResponse(status_code=503, content={"model_loaded": False, "error": str(e)[:200]})


@app.post("/refresh_pool")
async def refresh_pool():
    """Remove stale GPU-tier model entries from the pool.

    Called by gaia-orchestrator after tier transitions (e.g., FOCUSING→AWAKE)
    to ensure Core's model pool doesn't route to non-existent GPU endpoints.
    """
    global _ai_manager
    if _ai_manager is None or not hasattr(_ai_manager, 'model_pool'):
        return JSONResponse(status_code=503, content={"ok": False, "error": "model pool not initialized"})
    result = _ai_manager.model_pool.refresh_pool()
    return {"ok": True, **result}


# ── Cognitive Status Aliases ───────────────────────────────────────────
# Convenience endpoints expected by test plans and gaia-doctor.
# These delegate to existing functionality.

@app.get("/cognitive/status")
async def cognitive_status():
    """Cognitive system status — alias of /status with cognitive framing."""
    global _agent_core, _ai_manager
    if _agent_core is None or _ai_manager is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_initialized", "cognitive_ready": False},
        )
    model_pool = _ai_manager.model_pool
    return {
        "status": "operational",
        "cognitive_ready": True,
        "current_persona": _ai_manager.status.get("current_persona"),
        "models_loaded": list(model_pool.models.keys()) if hasattr(model_pool, "models") else [],
    }


@app.get("/cognitive/monitor")
async def cognitive_monitor():
    """Lightweight cognitive health monitor for dashboards and test plans."""
    global _agent_core, _ai_manager
    initialized = _agent_core is not None and _ai_manager is not None
    info: dict = {
        "cognitive_initialized": initialized,
        "service": "gaia-core",
    }
    if initialized:
        info["current_persona"] = _ai_manager.status.get("current_persona")
        info["turn_semaphore_locked"] = _turn_semaphore.locked()
    return info


def get_audio_context_for_prompt(max_entries: int = 10, max_chars: int = 2000) -> str | None:
    """Return formatted audio context for prompt injection.

    Called by the prompt builder. Returns None if listening is inactive
    or the buffer is empty.
    """
    if not _audio_listening_active or not _audio_context_buffer:
        return None

    lines = []
    total_chars = 0
    # Take the most recent entries, newest last
    entries = list(_audio_context_buffer)[-max_entries:]
    for entry in entries:
        markers = entry.get("context_markers", [])
        marker_str = f" [{', '.join(markers)}]" if markers else ""
        line = f"[{entry['timestamp']}]{marker_str} {entry['text']}"
        if total_chars + len(line) > max_chars:
            break
        lines.append(line)
        total_chars += len(line)

    if not lines:
        return None

    return (
        "── Ambient Audio Context (system audio transcription) ──\n"
        + "\n".join(lines)
        + "\n── End Audio Context ──"
    )
