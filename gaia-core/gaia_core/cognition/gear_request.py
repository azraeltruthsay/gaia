"""Asked in words to change gears, code changes them (wt65, 2026-12-24).

"Shift into gear 2", "relax back down to core", "shift to gear 1", "go into
park": she had no way to act on these. Gear 2 sometimes happened through the
deep-focus path, with an invented manage(gear_shift) call in her reply; gear 1
got "I don't have a gear_shift tool". Here code reads the request, checks who
asked, asks the orchestrator, and the reply says what the gearbox did:

  - Only Azrael, by the transport (his Discord id or the web UI through a
    signed request, or the signed gaia CLI): behavior.request_gear_shift, T2.
    A display name or a claim in the message isn't identity. Anyone else is
    told it's his call and nothing changes.
  - Never during training (MEDITATION) or maintenance mode, and only from the
    everyday gears (1, 2, P): a voice session or sleep isn't interrupted.
  - The reply names the new gear only once /lifecycle/state reads it. An
    accepted shift that hasn't finished is reported as that.

Gear 1 is also the release from deep focus ("stop focusing", "come back
down"); deep focus itself (T1) stays with model_select.focus: phrases its
pattern takes are left to it.

Not the resting gear (!gear1 / !gear2, gear_switch.py) and not a nap or sleep
(rest_request.py, where she decides). "Back to your resting gear" shifts to
the resting gear now without changing it.

Flag: GEAR_REQUEST_ENABLED (default off).
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Callable, Optional

logger = logging.getLogger("GAIA.GearRequest")

AWAKE, FOCUSING, PARKED, RESTING = "awake", "focusing", "parked", "resting"

# The orchestrator's routes for each gear (all fire-and-forget: "ok" means started).
ROUTES = {AWAKE: "/consciousness/awake", FOCUSING: "/consciousness/focusing", PARKED: "/consciousness/park"}
# How long to wait for the lifecycle state to read the target (measured
# 2026-11-17: 1 -> 2 ~24-52 s, 2 -> 1 ~15 s; the focus path allows 300 s).
WAIT_S = {AWAKE: 180.0, FOCUSING: 300.0, PARKED: 90.0}
POLL_S = 3.0
EVERYDAY = (AWAKE, FOCUSING, PARKED)

SAYS = {
    AWAKE: "in gear 1 (Core on the GPU is my voice, Prime thinks from the CPU)",
    FOCUSING: "in gear 2 (Prime on the GPU is my voice, Core listens from the CPU)",
    PARKED: "parked (the GPU is empty and Core is on the CPU)",
}
NAMES = {AWAKE: "gear 1", FOCUSING: "gear 2", PARKED: "park"}
STATE_WORDS = {
    "listening": "in gear 1+ (a voice session)",
    "sleep": "asleep",
    "deep_sleep": "in deep sleep",
    "meditation": "training (the GPU is lent to study)",
    "transitioning": "changing gears already",
}


def enabled() -> bool:
    return os.environ.get("GEAR_REQUEST_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")


# ── Reading the request ─────────────────────────────────────────────────

_VERB = (r"(?:shift|switch|change|go|move|drop|get|put|head|come|step|relax|bring|return|"
         r"back|ease|kick|pop|slip|settle)")
_TARGET = (r"(?P<g1>gear\s*(?:1|one)\b|(?:to|into|onto)\s+(?:the\s+)?core\b)"
           r"|(?P<g2>gear\s*(?:2|two)\b|(?:to|into|onto)\s+(?:the\s+)?prime\b)"
           r"|(?P<gp>gear\s*p\b|(?:to|into)\s+park(?:ed)?\b)"
           r"|(?P<rest>resting\s+gear\b)")
# The verb as said to her (imperative): "I shifted my car into gear 2" isn't a request.
_REQUEST_RE = re.compile(rf"\b{_VERB}\b[\s\w',]{{0,40}}?(?:{_TARGET})", re.IGNORECASE)
# The release from deep focus: gear 1.
_RELEASE_RE = re.compile(
    r"\b(?:stop|quit|done|finish(?:ed)?)\s+focusing\b|\bunfocus\b"
    r"|\b(?:relax|ease|come|drop|shift|step|settle)\s+(?:back\s+)?down\b"
    r"|\brelease\s+(?:the\s+|your\s+)?focus\b"
    # Azrael 2026-12-24: "at ease" brings her from gear 2 to gear 1
    r"|\bat\s+ease\b|\bstand\s+down\b", re.IGNORECASE)
_QUESTION_RE = re.compile(r"^\W*(?:what|which|why|how|when|are|is|was|were|do|does|did|have|has)\b",
                          re.IGNORECASE)
_NEGATED_RE = re.compile(r"\b(?:don'?t|do\s+not|never|no\s+need\s+to|shouldn'?t|not)\b", re.IGNORECASE)
# What may be said around the request: anything more and it's a message that
# also asks something else, which the conversation answers.
_FILLER = frozenset("""
please gaia can could would will you now ok okay hey go ahead and the gears gear back down up for me
let's lets let us just into to of right thanks thank a bit little time it's its i want need yourself
over there your mode again quickly
""".split())
MAX_LEFTOVER = 3


def parse(text: str) -> Optional[str]:
    """AWAKE, FOCUSING, PARKED or RESTING for a message that only asks to
    change gears; None for anything else (a question about gears, a refusal,
    a message that asks for more, a deep-focus phrase)."""
    t = (text or "").strip()
    if not t or len(t) > 160 or _QUESTION_RE.search(t) or _NEGATED_RE.search(t):
        return None
    try:
        from gaia_core.cognition.agent_core import _wants_focus_transition
        if _wants_focus_transition(t.lower(), ""):
            return None  # deep focus (T1) keeps its own path
    except Exception:
        pass
    m = _REQUEST_RE.search(t)
    if m:
        target = (AWAKE if m.group("g1") else FOCUSING if m.group("g2")
                  else PARKED if m.group("gp") else RESTING)
    else:
        m = _RELEASE_RE.search(t)
        if not m:
            return None
        target = AWAKE
    rest = (t[:m.start()] + " " + t[m.end():]).lower()
    leftover = [w for w in re.findall(r"[a-z0-9']+", rest) if w not in _FILLER]
    if len(leftover) > MAX_LEFTOVER:
        return None
    return target


# ── A retry ─────────────────────────────────────────────────────────────
# "What about now? Can you shift now?" right after a request that didn't go
# through (maintenance, a busy gearbox) names no gear: it means the last one.
_RETRY_RE = re.compile(
    r"\b(?:shift|switch|change\s+gears?)\b[\s\w',]{0,20}?\bnow\b"
    r"|\b(?:what|how)\s+about\s+now\b|\btry\s+(?:it\s+|that\s+)?again\b", re.IGNORECASE)
RETRY_WINDOW_S = 600
_last: dict = {}   # session_id -> (target, when)


def note_request(session_id: str, target: str, clock: Callable = time.time) -> None:
    _last[session_id] = (target, clock())


def retry_target(text: str, session_id: str, clock: Callable = time.time) -> Optional[str]:
    """The gear asked for last in this conversation, when this message only
    asks to try it again (and is short: a sentence about something else isn't)."""
    t = (text or "").strip()
    if not t or len(t) > 80 or not _RETRY_RE.search(t):
        return None
    last = _last.get(session_id)
    if not last or clock() - last[1] > RETRY_WINDOW_S:
        return None
    return last[0]


# ── Who asked ───────────────────────────────────────────────────────────

def operator_verified(session_id: str) -> bool:
    """Azrael by the transport, and the request signed: told_facts.speaker's
    operator, and its verified mark. Under OPERATOR_IDENTITY_MODE=log an
    unsigned operator label still counts elsewhere; a gear change doesn't take it."""
    try:
        from gaia_core.models.turn_context import speaker_for
        who = speaker_for(session_id) or {}
    except Exception:
        return False
    return who.get("operator") is True and who.get("verified") is True


def refusal() -> str:
    name = os.environ.get("GAIA_OPERATOR_NAME", "Azrael")
    return (f"Changing my gears is {name}'s call, from {name}'s own account or the dashboard, "
            "so I haven't changed anything.")


# ── Asking the gearbox ──────────────────────────────────────────────────

def _orchestrator() -> str:
    return os.environ.get("ORCHESTRATOR_ENDPOINT", "http://gaia-orchestrator:6410")


def _get(path: str) -> Optional[dict]:
    try:
        import httpx
        r = httpx.get(f"{_orchestrator()}{path}", timeout=8)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def _post(path: str) -> dict:
    """The route's answer; {"ok": False, "error": ...} when it refused or failed."""
    try:
        import httpx
        r = httpx.post(f"{_orchestrator()}{path}", json={"reason": "asked in chat"}, timeout=30)
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200:
            body = dict(body or {}, ok=False)
            body.setdefault("error", f"HTTP {r.status_code}")
        return body if isinstance(body, dict) else {"ok": False, "error": "unreadable answer"}
    except Exception as e:
        return {"ok": False, "error": e.__class__.__name__}


def _state(get) -> Optional[str]:
    snap = get("/lifecycle/state") or {}
    return str(snap.get("state") or "").lower() or None


def _maintenance() -> bool:
    try:
        from gaia_common.utils.maintenance import is_maintenance_active
        return is_maintenance_active()
    except Exception:
        return False


def _words(state: Optional[str]) -> str:
    if state in SAYS:
        return SAYS[state]
    return STATE_WORDS.get(state or "", state or "in a state I couldn't read")


def handle(target: str, session_id: str, *, get: Callable = _get, post: Callable = _post,
           sleep: Callable = time.sleep, clock: Callable = time.time,
           maintenance: Callable = _maintenance, verified: Optional[bool] = None):
    """Generator: progress tokens; returns her reply, worded from what the
    gearbox answered."""
    if verified is None:
        verified = operator_verified(session_id)
    if not verified:
        logger.info("Gear request (%s) from someone not verified as the operator: refused", target)
        return refusal()
    if os.environ.get("GAIA_IS_CANDIDATE"):
        return "I'm the candidate here; I don't drive the gearbox, so nothing changed."
    if maintenance():
        logger.info("Gear request (%s) refused: maintenance mode", target)
        return "Maintenance mode is on, so the GPU stays as it is; I haven't changed gears."
    now = _state(get)
    if now is None:
        return "I couldn't read my gear from the gearbox just now, so I haven't changed anything."
    if now == "meditation":
        return "I'm training right now (the GPU is lent to study), so I can't change gears until it ends."
    if target == RESTING:
        resting = (get("/lifecycle/resting_gear") or {}).get("state")
        if resting not in (AWAKE, FOCUSING):
            return "I couldn't read which gear I rest in, so I haven't changed anything."
        target = resting
    if now == target:
        return f"I'm already {_words(now)}."
    if now not in EVERYDAY:
        return f"I'm {_words(now)} right now, so I haven't changed gears; ask again once that's over."
    out = post(ROUTES[target])
    if not out.get("ok"):
        why = out.get("error") or out.get("detail") or out.get("message") or "no reason given"
        logger.warning("Gear request %s -> %s refused by the gearbox: %s", now, target, why)
        if out.get("state") == "suppressed":
            return "The gearbox is in maintenance mode, so I haven't changed gears."
        return f"The gearbox refused the shift to {NAMES[target]} ({why}); I'm still {_words(now)}."
    logger.info("Gear request: %s -> %s started for the operator", now, target)
    yield {"type": "token", "value": f"[(i) Shifting to {NAMES[target]}...]\n"}
    yield {"type": "flush"}
    start = clock()
    state = now
    while clock() - start < WAIT_S[target]:
        sleep(POLL_S)
        state = _state(get)
        if state == target:
            logger.info("Gear request: %s confirmed after %.0f s", target, clock() - start)
            return f"Done: I'm {_words(target)}."
    logger.warning("Gear request: %s not reached after %.0f s (state %s)", target, WAIT_S[target], state)
    return (f"The gearbox accepted the shift to {NAMES[target]}, but after {int(WAIT_S[target])} s "
            f"I'm {_words(state)}; it hasn't finished.")
