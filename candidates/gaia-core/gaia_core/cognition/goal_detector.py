"""
Goal Detection Module — detects and carries user goals across conversation turns.

Three detection paths:
  1. Fast-path — self-evident intents map directly to a goal
  2. Session-carry — active goal carries forward with decay
  3. LLM inference — Lite model classifies ambiguous goals (~280 tokens)
"""
from __future__ import annotations

import logging
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, List, NamedTuple, Optional

from gaia_common.protocols.cognition_packet import (
    CognitionPacket,
    DetectedGoal,
    GoalConfidence,
    GoalState,
)

logger = logging.getLogger("GAIA.GoalDetector")

# Maximum turns an active goal carries before decaying to LOW confidence
MAX_CARRY_TURNS = 8

# A goal nothing has confirmed for this long isn't carried (2027-01-02: a
# channel still carried "the card pack opener" from 2026-12-17). Inference
# refreshes detected_at; only carrying keeps the old one.
MAX_CARRY_AGE_S = float(os.environ.get("GOAL_CARRY_MAX_AGE_S", "21600"))

# Fast-path: intent string → (goal_id, description)
FAST_PATH_MAP: dict[str, tuple[str, str]] = {
    "greeting": ("casual_conversation", "Casual greeting or social interaction"),
    "farewell": ("casual_conversation", "Wrapping up conversation"),
    "question": ("information_seeking", "Seeking specific information or answers"),
    "help_request": ("task_assistance", "Requesting help with a task"),
    "tool_use": ("task_execution", "Executing a specific tool-based task"),
    "clarification": ("information_seeking", "Clarifying previously discussed information"),
    "acknowledgement": ("casual_conversation", "Acknowledging or confirming understanding"),
}

# How much of the conversation the goal is inferred from (rdq1.7, 2026-12-01):
# it used to see only the current message, so "overarching" meant this one.
HISTORY_MESSAGES = 4
HISTORY_CHARS = 300
# How long the goal section waits for the background inference before using
# the carried goal (the result is then kept for the next turn).
WAIT_SECONDS = 0.3

# One background worker: the inference starts early in the turn, alongside
# retrieval and intent detection, instead of on the turn's critical path.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="goal")
# Results that arrived after their turn used the carried goal, by session;
# the next turn persists them (only the turn's own thread writes the session).
_LATE: Dict[str, "DetectedGoal"] = {}
_LATE_LOCK = threading.Lock()

class InferredGoal(NamedTuple):
    """What the background inference returns: the goal, and whether the
    turn needs knowledge from outside her memory (None: it didn't say)."""
    goal: "DetectedGoal"
    needs_outside: Optional[bool]


_NEEDS_RE = re.compile(r"NEEDS_OUTSIDE:\s*(yes|no)\b", re.IGNORECASE)


def needs_outside_from(text: str) -> Optional[bool]:
    m = _NEEDS_RE.search(text or "")
    return None if not m else m.group(1).lower() == "yes"


def needs_outside_world(inference: Optional[Future], wait: float = 0.0) -> Optional[bool]:
    """The model's judgement on whether this turn needs outside knowledge:
    True/False, or None when it isn't in (not started, not done, or silent).
    Read when the knowledge router decides on the web."""
    if inference is None:
        return None
    try:
        res = inference.result(timeout=wait) if wait else (inference.result() if inference.done() else None)
    except Exception:
        return None
    return res.needs_outside if isinstance(res, InferredGoal) else None


# LLM prompt template — kept lean
_GOAL_PROMPT = """\
Given the conversation so far, the user's latest message and its detected intent, classify what the user is trying to accomplish overall in 1-2 words (snake_case) and a brief description. If the conversation has moved on to something new, give the new goal.

Recent conversation:
{history}

Intent: {intent}
User message: {user_input}

Also say whether answering needs facts from outside GAIA's own memory and this conversation (public facts, current events, references, documents on the web): yes or no. Greetings, thanks, feelings, plans, creative writing, and questions about GAIA herself, the user, or this conversation are no.

Respond in exactly this format:
GOAL_ID: <snake_case_id>
DESCRIPTION: <one sentence description>
CONFIDENCE: high|medium|low
NEEDS_OUTSIDE: yes|no"""


def _parse_goal_confidence(raw: str) -> GoalConfidence:
    """Parse a GoalConfidence from a stored string, handling both value
    format (``"high"``) and repr format (``"GoalConfidence.HIGH"``).
    """
    if isinstance(raw, GoalConfidence):
        return raw
    s = str(raw).strip()
    # Strip enum class prefix if present (e.g. "GoalConfidence.HIGH" → "HIGH")
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    # Try by member name first (HIGH/MEDIUM/LOW), then by value (high/medium/low)
    try:
        return GoalConfidence[s.upper()]
    except KeyError:
        pass
    try:
        return GoalConfidence(s.lower())
    except ValueError:
        logger.warning("Unrecognised GoalConfidence '%s' — defaulting to MEDIUM", raw)
        return GoalConfidence.MEDIUM


class GoalDetector:
    """Detects and manages user goals across conversation turns."""

    def __init__(self, config=None):
        self.config = config

    def detect(
        self,
        packet: CognitionPacket,
        session_manager,
        session_id: str,
        model_pool=None,
        inference: Optional[Future] = None,
        infer_now: bool = True,
    ) -> GoalState:
        """The turn's goal.

        Fast path for self-evident intents. Otherwise the goal is inferred
        every turn from the recent conversation (start_inference, begun early
        in the turn); a goal that differs from the carried one is a shift. If
        the inference isn't ready within WAIT_SECONDS, the carried goal is
        used and the result is kept for the next turn. Without an inference
        handle: carry, else infer now (the old path)."""
        intent_str = packet.intent.user_intent if packet.intent else ""
        user_input = packet.content.original_prompt if packet.content else ""

        # Path 1: Fast-path — direct intent→goal mapping. d3px.5: her reading
        # first: talk is casual conversation, anything else is inferred; the
        # label map only without a reading.
        try:
            from gaia_core.utils.prompt_builder import talk_by_reading
            _talk = talk_by_reading(packet)
        except Exception:
            _talk = None
        if _talk is None:
            fast_goal = self._fast_path_detect(intent_str, user_input)
        elif _talk:
            fast_goal = self._fast_path_detect("greeting", user_input)
        else:
            fast_goal = None
        if fast_goal:
            state = GoalState(current_goal=fast_goal, turn_count=0)
            self._persist_goal(session_manager, session_id, state)
            logger.info(f"Goal fast-path: {fast_goal.goal_id} ({fast_goal.confidence.value})")
            return state

        if inference is not None:
            with _LATE_LOCK:
                late = _LATE.pop(session_id, None)
            carried = self._session_carry(session_manager, session_id, persist=False)
            if late is not None:   # last turn's inference, finished after that turn
                carried = self._adopt(carried, late)
            try:
                goal = _goal_of(inference.result(timeout=WAIT_SECONDS))
            except Exception:
                goal = None
                if not inference.done():
                    inference.add_done_callback(lambda f, sid=session_id: _keep_late(sid, f))
                    logger.info("Goal inference not ready; using the carried goal, keeping the result for next turn")
            state = self._adopt(carried, goal) if goal else (carried or GoalState())
            if state.current_goal:
                self._persist_goal(session_manager, session_id, state)
                logger.info(f"Goal: {state.current_goal.goal_id} ({state.current_goal.source}, "
                            f"turn {state.turn_count}, shifts {state.goal_shifts})")
            return state

        # Path 2: Session carry — reuse active goal from previous turn
        carried = self._session_carry(session_manager, session_id)
        if carried:
            logger.info(
                f"Goal carry: {carried.current_goal.goal_id} "
                f"(turn {carried.turn_count}, {carried.current_goal.confidence.value})"
            )
            return carried

        # Path 3: LLM inference via Lite model (not when the caller has no
        # mind on the GPU to spare: on the CPU it slows the whole turn)
        if not infer_now:
            return GoalState()
        llm_goal = self._llm_detect(packet, model_pool)
        if llm_goal:
            state = GoalState(current_goal=llm_goal, turn_count=0)
            self._persist_goal(session_manager, session_id, state)
            logger.info(f"Goal LLM-detected: {llm_goal.goal_id} ({llm_goal.confidence.value})")
            return state

        # No goal detected — return empty state
        return GoalState()

    @staticmethod
    def _adopt(carried: Optional[GoalState], goal: "DetectedGoal") -> GoalState:
        """The inferred goal as this turn's: the same goal continues (its turn
        count goes on), a different one is a shift (the old one is kept)."""
        if carried and carried.current_goal and carried.current_goal.goal_id == goal.goal_id:
            return GoalState(current_goal=goal, previous_goals=list(carried.previous_goals or []),
                             turn_count=carried.turn_count, goal_shifts=carried.goal_shifts)
        previous = list(carried.previous_goals or []) if carried else []
        if carried and carried.current_goal:
            previous = (previous + [carried.current_goal])[-5:]
        shifts = (carried.goal_shifts + 1) if carried and carried.current_goal else 0
        return GoalState(current_goal=goal, previous_goals=previous, turn_count=0, goal_shifts=shifts)

    def start_inference(self, packet: CognitionPacket, session_manager, session_id: str,
                        model_pool, intent: str = "", role: str = "lite") -> Optional[Future]:
        """Begin inferring the goal in the background; detect() collects it.
        role: the model to ask (the caller passes the one on the GPU)."""
        user_input = packet.content.original_prompt if packet.content else ""
        if model_pool is None or not (user_input or "").strip():
            return None
        history = _recent_history(session_manager, session_id)
        return _EXECUTOR.submit(self._infer, user_input, intent or "unknown", history, model_pool, role)

    def _infer(self, user_input: str, intent: str, history: str, model_pool,
               role: str = "lite") -> Optional[InferredGoal]:
        try:
            llm = model_pool.get_model_for_role(role)
        except Exception:
            llm = None
        if llm is None:
            return None
        prompt = _GOAL_PROMPT.format(history=history or "(none)", intent=intent,
                                     user_input=user_input[:500])
        try:
            result = llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=128)
            text = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            goal = self._parse_llm_response(text)
            return InferredGoal(goal, needs_outside_from(text)) if goal else None
        except Exception as e:
            logger.warning(f"Goal inference failed: {e}")
            return None

    # ── Fast-path detection ──────────────────────────────────────────

    def _fast_path_detect(self, intent: str, user_input: str) -> Optional[DetectedGoal]:
        """Map well-known intents directly to goals without LLM inference."""
        intent_lower = intent.lower().strip()
        if intent_lower in FAST_PATH_MAP:
            goal_id, description = FAST_PATH_MAP[intent_lower]
            return DetectedGoal(
                goal_id=goal_id,
                description=description,
                confidence=GoalConfidence.HIGH,
                detected_at=datetime.now(timezone.utc).isoformat(),
                source="fast_path",
            )
        return None

    # ── Session carry ────────────────────────────────────────────────

    def _session_carry(self, session_manager, session_id: str, persist: bool = True) -> Optional[GoalState]:
        """Carry forward the active goal from the previous turn with decay."""
        if session_manager is None:
            return None

        stored = session_manager.get_session_meta(session_id, "goal_state")
        if not stored or not stored.get("current_goal"):
            return None

        turn_count = stored.get("turn_count", 0) + 1
        goal_data = stored["current_goal"]
        try:
            _at = datetime.fromisoformat(str(goal_data.get("detected_at", "")).replace("Z", "+00:00"))
            if _at.tzinfo is None:
                _at = _at.replace(tzinfo=timezone.utc)
            if (datetime.now(timezone.utc) - _at).total_seconds() > MAX_CARRY_AGE_S:
                logger.info("Goal carry: '%s' is stale (confirmed %s); not carried",
                            goal_data.get("goal_id"), goal_data.get("detected_at"))
                return None
        except (TypeError, ValueError):
            pass

        # Decay: after MAX_CARRY_TURNS, drop confidence to LOW
        if turn_count >= MAX_CARRY_TURNS:
            confidence = GoalConfidence.LOW
        else:
            confidence = _parse_goal_confidence(goal_data.get("confidence", "medium"))

        carried_goal = DetectedGoal(
            goal_id=goal_data["goal_id"],
            description=goal_data["description"],
            confidence=confidence,
            detected_at=goal_data["detected_at"],
            source="session_carry",
        )

        previous = []
        for pg in stored.get("previous_goals", []):
            pg = dict(pg)  # shallow copy so we don't mutate the stored dict
            pg["confidence"] = _parse_goal_confidence(pg.get("confidence", "medium"))
            previous.append(DetectedGoal(**pg))

        state = GoalState(
            current_goal=carried_goal,
            previous_goals=previous,
            turn_count=turn_count,
            goal_shifts=stored.get("goal_shifts", 0),
        )
        # Persist updated turn count
        if persist:
            self._persist_goal(session_manager, session_id, state)
        return state

    # ── LLM inference ────────────────────────────────────────────────

    def _llm_detect(self, packet: CognitionPacket, model_pool) -> Optional[DetectedGoal]:
        """Use the Lite model for goal classification when fast-path fails."""
        if model_pool is None:
            return None

        try:
            llm = model_pool.get_model_for_role("lite")
        except Exception:
            llm = None
        if llm is None:
            return None

        intent_str = packet.intent.user_intent if packet.intent else "unknown"
        user_input = packet.content.original_prompt if packet.content else ""
        if not user_input.strip():
            return None

        prompt = _GOAL_PROMPT.format(history="(none)", intent=intent_str, user_input=user_input[:500])

        try:
            result = llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=128,
            )
            response_text = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            return self._parse_llm_response(response_text)
        except Exception as e:
            logger.warning(f"Goal LLM inference failed: {e}")
            return None

    @staticmethod
    def _parse_llm_response(text: str) -> Optional[DetectedGoal]:
        """Parse the structured LLM response into a DetectedGoal."""
        goal_id_match = re.search(r"GOAL_ID:\s*(.+)", text)
        desc_match = re.search(r"DESCRIPTION:\s*(.+)", text)
        conf_match = re.search(r"CONFIDENCE:\s*(high|medium|low)", text, re.IGNORECASE)

        if not goal_id_match:
            return None

        goal_id = re.sub(r"[^a-z0-9_]", "_", goal_id_match.group(1).strip().lower())
        description = desc_match.group(1).strip() if desc_match else goal_id.replace("_", " ")
        confidence_str = conf_match.group(1).lower() if conf_match else "medium"

        return DetectedGoal(
            goal_id=goal_id,
            description=description,
            confidence=GoalConfidence(confidence_str),
            detected_at=datetime.now(timezone.utc).isoformat(),
            source="llm",
        )

    # ── Goal shift handling ──────────────────────────────────────────

    @staticmethod
    def handle_goal_shift(
        new_goal_desc: str,
        packet: CognitionPacket,
        session_manager,
        session_id: str,
    ):
        """Process a GOAL_SHIFT directive from the LLM response."""
        goal_id = re.sub(r"[^a-z0-9_]", "_", new_goal_desc.strip().lower())[:64]

        new_goal = DetectedGoal(
            goal_id=goal_id,
            description=new_goal_desc.strip(),
            confidence=GoalConfidence.MEDIUM,
            detected_at=datetime.now(timezone.utc).isoformat(),
            source="llm",
        )

        # Archive current goal if present
        previous = []
        if packet.goal_state and packet.goal_state.current_goal:
            previous = list(packet.goal_state.previous_goals or [])
            previous.append(packet.goal_state.current_goal)

        shifts = (packet.goal_state.goal_shifts if packet.goal_state else 0) + 1

        new_state = GoalState(
            current_goal=new_goal,
            previous_goals=previous,
            turn_count=0,
            goal_shifts=shifts,
        )

        packet.goal_state = new_state

        if session_manager is not None:
            GoalDetector._persist_goal_static(session_manager, session_id, new_state)

        logger.info(f"Goal shift → {goal_id} (shift #{shifts})")

    # ── Persistence helpers ──────────────────────────────────────────

    def _persist_goal(self, session_manager, session_id: str, state: GoalState):
        """Persist goal state to session meta."""
        GoalDetector._persist_goal_static(session_manager, session_id, state)

    @staticmethod
    def _persist_goal_static(session_manager, session_id: str, state: GoalState):
        """Static persistence — usable from handle_goal_shift."""
        if session_manager is None:
            return
        serialized = {
            "current_goal": state.current_goal.to_dict() if state.current_goal else None,
            "previous_goals": [pg.to_dict() for pg in (state.previous_goals or [])],
            "turn_count": state.turn_count,
            "goal_shifts": state.goal_shifts,
        }
        session_manager.set_session_meta(session_id, "goal_state", serialized)


def _goal_of(res) -> Optional["DetectedGoal"]:
    return res.goal if isinstance(res, InferredGoal) else res


def _keep_late(session_id: str, fut: Future) -> None:
    try:
        goal = _goal_of(fut.result())
    except Exception:
        return
    if goal is not None:
        with _LATE_LOCK:
            _LATE[session_id] = goal


def _recent_history(session_manager, session_id: str) -> str:
    """The last few exchanges, trimmed, oldest first."""
    try:
        msgs: List[dict] = list(session_manager.get_history(session_id) or [])[-HISTORY_MESSAGES:]
    except Exception:
        return ""
    lines = []
    for m in msgs:
        role = "User" if m.get("role") == "user" else "GAIA"
        text = " ".join(str(m.get("content") or "").split())[:HISTORY_CHARS]
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)
