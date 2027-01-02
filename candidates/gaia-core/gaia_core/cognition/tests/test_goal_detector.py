"""Unit tests for GoalDetector."""

from datetime import datetime, timezone
from unittest.mock import MagicMock


from gaia_common.protocols.cognition_packet import (
    CognitionPacket,
    Content,
    Context,
    Constraints,
    DetectedGoal,
    GoalConfidence,
    GoalState,
    Governance,
    Header,
    Intent,
    Metrics,
    Model,
    Persona,
    PersonaRole,
    Response,
    Reasoning,
    Routing,
    Safety,
    SessionHistoryRef,
    Status,
    PacketState,
    TargetEngine,
    SystemTask,
    TokenUsage,
)
from gaia_core.cognition.goal_detector import GoalDetector, MAX_CARRY_TURNS


# ── Helpers ──────────────────────────────────────────────────────────


def _make_packet(user_intent: str = "greeting", user_input: str = "Hello!") -> CognitionPacket:
    """Build a minimal CognitionPacket for testing."""
    return CognitionPacket(
        version="0.3",
        header=Header(
            datetime=datetime.now(timezone.utc).isoformat(),
            session_id="test-session",
            packet_id="pkt-001",
            sub_id="sub-001",
            persona=Persona(identity_id="Prime", persona_id="Default", role=PersonaRole.DEFAULT),
            origin="user",
            routing=Routing(target_engine=TargetEngine.PRIME),
            model=Model(name="test", provider="test", context_window_tokens=4096),
        ),
        intent=Intent(user_intent=user_intent, system_task=SystemTask.STREAM, confidence=0.9),
        context=Context(
            session_history_ref=SessionHistoryRef(type="ref", value="test"),
            cheatsheets=[],
            constraints=Constraints(max_tokens=1024, time_budget_ms=5000, safety_mode="standard"),
        ),
        content=Content(original_prompt=user_input),
        reasoning=Reasoning(),
        response=Response(candidate="", confidence=0.0, stream_proposal=False),
        governance=Governance(safety=Safety(execution_allowed=True, dry_run=True)),
        metrics=Metrics(token_usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0), latency_ms=0),
        status=Status(finalized=False, state=PacketState.PROCESSING),
    )


def _make_session_manager(meta: dict | None = None):
    """Build a mock SessionManager with optional pre-loaded meta."""
    sm = MagicMock()
    store: dict = meta if meta is not None else {}
    sm.get_session_meta.side_effect = lambda sid, key, default=None: store.get(key, default)
    sm.set_session_meta.side_effect = lambda sid, key, value: store.__setitem__(key, value)
    return sm


# ── Fast-Path Tests ──────────────────────────────────────────────────


class TestFastPath:
    def test_greeting_maps_to_casual_conversation(self):
        packet = _make_packet(user_intent="greeting", user_input="Hey there!")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=None, session_id="s1")
        assert state.current_goal is not None
        assert state.current_goal.goal_id == "casual_conversation"
        assert state.current_goal.confidence == GoalConfidence.HIGH
        assert state.current_goal.source == "fast_path"

    def test_question_maps_to_information_seeking(self):
        packet = _make_packet(user_intent="question", user_input="What is quantum computing?")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=None, session_id="s1")
        assert state.current_goal.goal_id == "information_seeking"

    def test_tool_use_maps_to_task_execution(self):
        packet = _make_packet(user_intent="tool_use", user_input="Run the diagnostics")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=None, session_id="s1")
        assert state.current_goal.goal_id == "task_execution"

    def test_help_request_maps_to_task_assistance(self):
        packet = _make_packet(user_intent="help_request", user_input="Help me debug this")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=None, session_id="s1")
        assert state.current_goal.goal_id == "task_assistance"


# ── Session Carry Tests ──────────────────────────────────────────────


class TestSessionCarry:
    def test_carries_active_goal(self):
        stored_goal = {
            "current_goal": {
                "goal_id": "debug_server",
                "description": "Debugging a server crash",
                "confidence": "high",
                "detected_at": datetime.now(timezone.utc).isoformat(),
                "source": "llm",
            },
            "previous_goals": [],
            "turn_count": 2,
            "goal_shifts": 0,
        }
        sm = _make_session_manager(meta={"goal_state": stored_goal})

        # Use an unknown intent so fast-path doesn't trigger
        packet = _make_packet(user_intent="unknown_complex", user_input="The logs show OOM errors")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=sm, session_id="s1")

        assert state.current_goal is not None
        assert state.current_goal.goal_id == "debug_server"
        assert state.current_goal.source == "session_carry"
        assert state.turn_count == 3  # was 2, incremented

    def test_a_goal_nothing_confirmed_for_hours_is_not_carried(self):
        from datetime import timedelta
        stored_goal = {
            "current_goal": {
                "goal_id": "build_tool",
                "description": "Discussing a card pack opener",
                "confidence": "medium",
                "detected_at": (datetime.now(timezone.utc) - timedelta(days=16)).isoformat(),
                "source": "session_carry",
            },
            "previous_goals": [],
            "turn_count": 3,
            "goal_shifts": 0,
        }
        sm = _make_session_manager(meta={"goal_state": stored_goal})
        packet = _make_packet(user_intent="unknown_complex", user_input="An idea about reading games")
        state = GoalDetector().detect(packet, session_manager=sm, session_id="s1", infer_now=False)
        assert state.current_goal is None

    def test_carry_decays_after_max_turns(self):
        stored_goal = {
            "current_goal": {
                "goal_id": "old_goal",
                "description": "Something old",
                "confidence": "high",
                "detected_at": datetime.now(timezone.utc).isoformat(),
                "source": "fast_path",
            },
            "previous_goals": [],
            "turn_count": MAX_CARRY_TURNS - 1,  # Will reach MAX_CARRY_TURNS on carry
            "goal_shifts": 0,
        }
        sm = _make_session_manager(meta={"goal_state": stored_goal})

        packet = _make_packet(user_intent="unknown_complex", user_input="Unrelated stuff")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=sm, session_id="s1")

        assert state.current_goal.confidence == GoalConfidence.LOW
        assert state.turn_count == MAX_CARRY_TURNS


# ── LLM Detection Tests ─────────────────────────────────────────────


class TestLLMDetect:
    def test_llm_detection_parses_response(self):
        mock_llm = MagicMock()
        mock_llm.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "GOAL_ID: debug_server_crash\nDESCRIPTION: User is debugging a server crash\nCONFIDENCE: high"}}]
        }
        mock_pool = MagicMock()
        mock_pool.get_model_for_role.return_value = mock_llm

        packet = _make_packet(user_intent="unknown_complex", user_input="My server keeps crashing with OOM errors")
        sm = _make_session_manager()
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=sm, session_id="s1", model_pool=mock_pool)

        assert state.current_goal is not None
        assert state.current_goal.goal_id == "debug_server_crash"
        assert state.current_goal.confidence == GoalConfidence.HIGH
        assert state.current_goal.source == "llm"

    def test_llm_detection_graceful_on_failure(self):
        mock_pool = MagicMock()
        mock_pool.get_model_for_role.side_effect = Exception("No model")

        packet = _make_packet(user_intent="unknown_complex", user_input="Help me please")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=None, session_id="s1", model_pool=mock_pool)

        # Should return empty state, not raise
        assert state.current_goal is None


# ── Goal Shift Tests ─────────────────────────────────────────────────


class TestGoalShift:
    def test_goal_shift_archives_previous(self):
        packet = _make_packet()
        old_goal = DetectedGoal(
            goal_id="old_goal",
            description="The old goal",
            confidence=GoalConfidence.HIGH,
            detected_at=datetime.now(timezone.utc).isoformat(),
            source="fast_path",
        )
        packet.goal_state = GoalState(current_goal=old_goal, turn_count=3, goal_shifts=0)

        sm = _make_session_manager()
        GoalDetector.handle_goal_shift("Debugging a new issue", packet, sm, "s1")

        assert packet.goal_state.current_goal.goal_id == "debugging_a_new_issue"
        assert packet.goal_state.goal_shifts == 1
        assert len(packet.goal_state.previous_goals) == 1
        assert packet.goal_state.previous_goals[0].goal_id == "old_goal"

    def test_goal_shift_without_previous_goal(self):
        packet = _make_packet()
        packet.goal_state = None

        sm = _make_session_manager()
        GoalDetector.handle_goal_shift("Brand new goal", packet, sm, "s1")

        assert packet.goal_state.current_goal is not None
        assert packet.goal_state.goal_shifts == 1
        assert len(packet.goal_state.previous_goals) == 0


# ── Edge Cases ───────────────────────────────────────────────────────


class TestEdgeCases:
    def test_no_goal_on_empty_input(self):
        packet = _make_packet(user_intent="unknown", user_input="")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=None, session_id="s1")
        assert state.current_goal is None

    def test_fast_path_takes_priority_over_carry(self):
        """Even with an active carried goal, fast-path wins if intent matches."""
        stored = {
            "current_goal": {
                "goal_id": "debug_server",
                "description": "Debugging",
                "confidence": "high",
                "detected_at": datetime.now(timezone.utc).isoformat(),
                "source": "llm",
            },
            "previous_goals": [],
            "turn_count": 1,
            "goal_shifts": 0,
        }
        sm = _make_session_manager(meta={"goal_state": stored})

        packet = _make_packet(user_intent="greeting", user_input="Hey!")
        detector = GoalDetector()
        state = detector.detect(packet, session_manager=sm, session_id="s1")

        # Fast-path greeting should win
        assert state.current_goal.goal_id == "casual_conversation"
        assert state.current_goal.source == "fast_path"

    def test_parse_llm_response_handles_garbage(self):
        result = GoalDetector._parse_llm_response("totally unparseable garbage")
        assert result is None

    def test_persistence_round_trip(self):
        """Goal state persisted via set_session_meta and retrievable."""
        sm = _make_session_manager()
        packet = _make_packet(user_intent="question", user_input="What is AI?")
        detector = GoalDetector()
        detector.detect(packet, session_manager=sm, session_id="s1")

        # Verify set_session_meta was called
        sm.set_session_meta.assert_called()
        call_args = sm.set_session_meta.call_args
        assert call_args[0][1] == "goal_state"
        persisted = call_args[0][2]
        assert persisted["current_goal"]["goal_id"] == "information_seeking"


# ── Background, conversation-aware inference (rdq1.7, 2026-12-01) ────


from concurrent.futures import Future  # noqa: E402

from gaia_core.cognition import goal_detector as gd  # noqa: E402


def _goal(gid: str) -> "gd.DetectedGoal":
    return gd.DetectedGoal(goal_id=gid, description=gid.replace("_", " "),
                           confidence=GoalConfidence.HIGH,
                           detected_at=datetime.now(timezone.utc).isoformat(), source="llm")


def _done(goal) -> Future:
    f = Future()
    f.set_result(goal)
    return f


class TestBackgroundInference:
    def setup_method(self):
        gd._LATE.clear()

    def test_ready_result_is_used(self):
        sm = _make_session_manager()
        state = GoalDetector().detect(_make_packet("chat", "plan my trip"), sm, "s1",
                                      inference=_done(_goal("trip_planning")))
        assert state.current_goal.goal_id == "trip_planning"
        assert sm.get_session_meta("s1", "goal_state")["current_goal"]["goal_id"] == "trip_planning"

    def test_a_different_goal_is_a_shift(self):
        sm = _make_session_manager()
        d = GoalDetector()
        d.detect(_make_packet("chat", "plan my trip"), sm, "s1", inference=_done(_goal("trip_planning")))
        state = d.detect(_make_packet("chat", "fix my code"), sm, "s1", inference=_done(_goal("debugging")))
        assert state.current_goal.goal_id == "debugging"
        assert state.goal_shifts == 1
        assert [g.goal_id for g in state.previous_goals] == ["trip_planning"]

    def test_the_same_goal_continues(self):
        sm = _make_session_manager()
        d = GoalDetector()
        d.detect(_make_packet("chat", "plan my trip"), sm, "s1", inference=_done(_goal("trip_planning")))
        state = d.detect(_make_packet("chat", "and hotels?"), sm, "s1", inference=_done(_goal("trip_planning")))
        assert state.goal_shifts == 0 and state.turn_count == 1

    def test_late_result_waits_for_the_next_turn(self, monkeypatch):
        monkeypatch.setattr(gd, "WAIT_SECONDS", 0.01)
        sm = _make_session_manager()
        d = GoalDetector()
        d.detect(_make_packet("chat", "plan my trip"), sm, "s1", inference=_done(_goal("trip_planning")))
        slow = Future()
        state = d.detect(_make_packet("chat", "fix my code"), sm, "s1", inference=slow)
        assert state.current_goal.goal_id == "trip_planning"      # carried this turn
        slow.set_result(_goal("debugging"))                       # arrives late
        assert gd._LATE["s1"].goal_id == "debugging"
        never = Future()
        state = d.detect(_make_packet("chat", "it throws"), sm, "s1", inference=never)
        assert state.current_goal.goal_id == "debugging" and state.goal_shifts == 1

    def test_prompt_carries_recent_conversation(self):
        sm = _make_session_manager()
        sm.get_history.return_value = [{"role": "user", "content": "I'm going to Lisbon"},
                                       {"role": "assistant", "content": "Lovely city."}]
        seen = {}

        class _LLM:
            def create_chat_completion(self, messages, **kw):
                seen["prompt"] = messages[0]["content"]
                return {"choices": [{"message": {"content": "GOAL_ID: trip_planning\nDESCRIPTION: plan\nCONFIDENCE: high"}}]}

        pool = MagicMock()
        pool.get_model_for_role.return_value = _LLM()
        fut = GoalDetector().start_inference(_make_packet("chat", "what should I pack?"), sm, "s1", pool, intent="chat")
        assert fut.result(timeout=5).goal.goal_id == "trip_planning"
        assert "User: I'm going to Lisbon" in seen["prompt"] and "GAIA: Lovely city." in seen["prompt"]


class TestNoGpuToSpare:
    def test_carries_only_without_inference(self):
        sm = _make_session_manager()
        pool = MagicMock()
        state = GoalDetector().detect(_make_packet("chat", "plan my trip"), sm, "s1",
                                      model_pool=pool, inference=None, infer_now=False)
        assert state.current_goal is None
        pool.get_model_for_role.assert_not_called()

    def test_role_is_passed_through(self):
        pool = MagicMock()
        pool.get_model_for_role.return_value = None
        fut = GoalDetector().start_inference(_make_packet("chat", "hi there"), _make_session_manager(),
                                             "s1", pool, role="prime")
        fut.result(timeout=5)
        pool.get_model_for_role.assert_called_with("prime")


class TestNeedsOutside:
    """The goal inference also judges whether the turn needs knowledge from
    outside her memory; the knowledge router reads it (2026-12-02)."""

    def test_parsed_from_the_reply(self):
        assert gd.needs_outside_from("GOAL_ID: x\nNEEDS_OUTSIDE: yes") is True
        assert gd.needs_outside_from("NEEDS_OUTSIDE: No") is False
        assert gd.needs_outside_from("GOAL_ID: x") is None

    def test_read_from_a_finished_inference(self):
        assert gd.needs_outside_world(_done(gd.InferredGoal(_goal("trip"), True))) is True
        assert gd.needs_outside_world(_done(gd.InferredGoal(_goal("chat"), False))) is False

    def test_unknown_when_not_in(self):
        assert gd.needs_outside_world(None) is None
        assert gd.needs_outside_world(Future()) is None              # not done, no wait
        assert gd.needs_outside_world(_done(_goal("old_style"))) is None

    def test_detect_still_gets_the_goal(self):
        sm = _make_session_manager()
        state = GoalDetector().detect(_make_packet("chat", "plan my trip"), sm, "s1",
                                      inference=_done(gd.InferredGoal(_goal("trip_planning"), True)))
        assert state.current_goal.goal_id == "trip_planning"

    def test_late_inferred_goal_is_kept_for_next_turn(self, monkeypatch):
        gd._LATE.clear()
        monkeypatch.setattr(gd, "WAIT_SECONDS", 0.01)
        slow = Future()
        GoalDetector().detect(_make_packet("chat", "x"), _make_session_manager(), "s9", inference=slow)
        slow.set_result(gd.InferredGoal(_goal("debugging"), False))
        assert gd._LATE["s9"].goal_id == "debugging"
