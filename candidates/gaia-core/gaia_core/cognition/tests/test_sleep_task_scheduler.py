"""Unit tests for SleepTaskScheduler."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from gaia_core.cognition.sleep_task_scheduler import SleepTask, SleepTaskScheduler


class FakeConfig:
    SLEEP_ENABLED = True
    SLEEP_IDLE_THRESHOLD_MINUTES = 5
    SLEEP_CHECKPOINT_DIR = "/tmp/test_sleep"


@pytest.fixture
def config():
    return FakeConfig()


@pytest.fixture
def scheduler(config):
    """Scheduler with default tasks registered."""
    return SleepTaskScheduler(config)


@pytest.fixture
def bare_scheduler(config):
    """Scheduler with NO tasks (for testing registration)."""
    import threading
    s = SleepTaskScheduler.__new__(SleepTaskScheduler)
    s.config = config
    s.model_pool = None
    s.agent_core = None
    s._timeline = None
    s._tasks = []
    s._wake_event = threading.Event()
    return s


# ------------------------------------------------------------------
# Registration
# ------------------------------------------------------------------


class TestRegistration:
    def test_default_tasks_registered(self, scheduler):
        assert len(scheduler._tasks) >= 11

    def test_default_task_ids(self, scheduler):
        ids = {t.task_id for t in scheduler._tasks}
        expected_subset = {
            "conversation_curation", "samvega_introspection",
            "blueprint_validation", "code_evolution",
            "initiative_cycle", "knowledge_research",
            "wiki_doc_regen", "adversarial_resilience_drill",
        }
        assert expected_subset.issubset(ids)

    def test_register_custom_task(self, bare_scheduler):
        task = SleepTask(
            task_id="custom",
            task_type="custom_type",
            priority=5,
            interruptible=False,
            estimated_duration_seconds=10,
            handler=lambda: None,
        )
        bare_scheduler.register_task(task)
        assert len(bare_scheduler._tasks) == 1
        assert bare_scheduler._tasks[0].task_id == "custom"


# ------------------------------------------------------------------
# Scheduling (priority + LRU)
# ------------------------------------------------------------------


class TestScheduling:
    def test_priority_ordering(self, bare_scheduler):
        """Lower priority number = higher priority (runs first)."""
        bare_scheduler.register_task(SleepTask(
            task_id="low", task_type="l", priority=3, interruptible=True,
            estimated_duration_seconds=10, handler=lambda: None,
        ))
        bare_scheduler.register_task(SleepTask(
            task_id="high", task_type="h", priority=1, interruptible=True,
            estimated_duration_seconds=10, handler=lambda: None,
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task.task_id == "high"

    def test_lru_within_same_priority(self, bare_scheduler):
        """Among tasks of equal priority, the least-recently-run is picked."""
        old = datetime(2020, 1, 1, tzinfo=timezone.utc)
        recent = datetime(2025, 1, 1, tzinfo=timezone.utc)

        bare_scheduler.register_task(SleepTask(
            task_id="recent", task_type="r", priority=1, interruptible=True,
            estimated_duration_seconds=10, handler=lambda: None, last_run=recent,
        ))
        bare_scheduler.register_task(SleepTask(
            task_id="old", task_type="o", priority=1, interruptible=True,
            estimated_duration_seconds=10, handler=lambda: None, last_run=old,
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task.task_id == "old"

    def test_never_run_beats_recently_run(self, bare_scheduler):
        """A task that has never run (last_run=None) should be chosen first."""
        recent = datetime(2025, 1, 1, tzinfo=timezone.utc)

        bare_scheduler.register_task(SleepTask(
            task_id="ran", task_type="r", priority=1, interruptible=True,
            estimated_duration_seconds=10, handler=lambda: None, last_run=recent,
        ))
        bare_scheduler.register_task(SleepTask(
            task_id="never", task_type="n", priority=1, interruptible=True,
            estimated_duration_seconds=10, handler=lambda: None, last_run=None,
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task.task_id == "never"

    def test_empty_scheduler_returns_none(self, bare_scheduler):
        assert bare_scheduler.get_next_task() is None


# ------------------------------------------------------------------
# Min-interval throttling (GAIA_Project-2wr)
# ------------------------------------------------------------------


class TestMinIntervalThrottling:
    def test_min_interval_blocks_until_elapsed(self, bare_scheduler):
        """A task with min_interval that ran recently is ineligible."""
        recent = datetime.now(timezone.utc) - timedelta(seconds=10)
        bare_scheduler.register_task(SleepTask(
            task_id="throttled", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            last_run=recent, min_interval_seconds=60,
        ))
        assert bare_scheduler.get_next_task() is None, \
            "throttled task should be ineligible (10s < 60s interval)"

    def test_min_interval_elapsed_allows_run(self, bare_scheduler):
        """After min_interval elapses, the task becomes eligible again."""
        old = datetime.now(timezone.utc) - timedelta(seconds=120)
        bare_scheduler.register_task(SleepTask(
            task_id="ready", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            last_run=old, min_interval_seconds=60,
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task is not None
        assert next_task.task_id == "ready"

    def test_p5_can_win_when_p1_is_throttled(self, bare_scheduler):
        """The bug repro: throttling hot P1 tasks lets P5 win their slots.

        Pre-fix, P1 tasks rotated among themselves at 6s and P5 never ran
        (15,000+ P1 runs, 0 P5 runs). With min_interval throttling, P5
        gets the slot when no eligible P1 task is available.
        """
        recent = datetime.now(timezone.utc) - timedelta(seconds=5)
        bare_scheduler.register_task(SleepTask(
            task_id="hot_p1", task_type="m", priority=1, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            last_run=recent, min_interval_seconds=60,
        ))
        bare_scheduler.register_task(SleepTask(
            task_id="penpal_review", task_type="PENPAL", priority=5,
            interruptible=True, estimated_duration_seconds=120,
            handler=lambda: None,
            min_interval_seconds=3600,
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task is not None
        assert next_task.task_id == "penpal_review", \
            "P5 task should be picked when P1 is throttled"

    def test_no_eligible_tasks_returns_none(self, bare_scheduler):
        """If every task is throttled, get_next_task returns None."""
        recent = datetime.now(timezone.utc) - timedelta(seconds=1)
        bare_scheduler.register_task(SleepTask(
            task_id="cooling_a", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            last_run=recent, min_interval_seconds=60,
        ))
        bare_scheduler.register_task(SleepTask(
            task_id="cooling_b", task_type="t", priority=2, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            last_run=recent, min_interval_seconds=60,
        ))
        assert bare_scheduler.get_next_task() is None

    def test_default_min_interval_zero_preserves_old_behavior(self, bare_scheduler):
        """Tasks without min_interval (default 0) behave as before."""
        recent = datetime.now(timezone.utc) - timedelta(seconds=1)
        bare_scheduler.register_task(SleepTask(
            task_id="unthrottled", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            last_run=recent,  # no min_interval — default 0
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task is not None
        assert next_task.task_id == "unthrottled"

    def test_never_run_task_is_eligible_regardless_of_min_interval(self, bare_scheduler):
        """A task with last_run=None bypasses the interval check —
        first run always allowed."""
        bare_scheduler.register_task(SleepTask(
            task_id="fresh", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=5, handler=lambda: None,
            min_interval_seconds=3600,  # would normally need 1hr cooldown
        ))
        next_task = bare_scheduler.get_next_task()
        assert next_task is not None
        assert next_task.task_id == "fresh"


# ------------------------------------------------------------------
# Penpal handler (GAIA_Project-2wr — serenity gate removed)
# ------------------------------------------------------------------


class TestPenpalReviewHandler:
    def test_handler_runs_regardless_of_serenity(self, bare_scheduler):
        """The serenity gate was blocking penpal forever. After 2wr,
        the handler proceeds even when not serene — penpal is I/O +
        LLM, not autonomous goal-setting."""
        # Force _is_serene to return False (the long-standing reality).
        # The handler must still call run_penpal_cycle.
        with patch.object(bare_scheduler, "_is_serene", return_value=False), \
             patch("gaia_core.cognition.penpal_protocol.run_penpal_cycle") as mock_run:
            mock_run.return_value = {"new_episodes": 0, "reviewed": 0}
            bare_scheduler._run_penpal_review()
            mock_run.assert_called_once()

    def test_handler_logs_at_info_when_no_episodes(self, bare_scheduler, caplog):
        """Skip + 'no episodes' messages should be INFO not DEBUG so
        operators can see what the handler did."""
        import logging
        caplog.set_level(logging.INFO, logger="GAIA.SleepTaskScheduler")
        with patch("gaia_core.cognition.penpal_protocol.run_penpal_cycle") as mock_run:
            mock_run.return_value = {"new_episodes": 0, "reviewed": 0}
            bare_scheduler._run_penpal_review()
        msgs = [r.message for r in caplog.records]
        assert any("no new episodes" in m.lower() for m in msgs), \
            f"expected 'no new episodes' INFO log, got: {msgs}"

    def test_handler_swallows_exceptions(self, bare_scheduler):
        """run_penpal_cycle failure should not propagate — sleep cycle
        keeps ticking."""
        with patch("gaia_core.cognition.penpal_protocol.run_penpal_cycle",
                   side_effect=RuntimeError("MCP down")):
            # Should not raise
            bare_scheduler._run_penpal_review()


# ------------------------------------------------------------------
# Execution
# ------------------------------------------------------------------


class TestExecution:
    def test_successful_execution(self, bare_scheduler):
        handler = MagicMock()
        task = SleepTask(
            task_id="ok", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=1, handler=handler,
        )
        bare_scheduler.register_task(task)

        result = bare_scheduler.execute_task(task)

        assert result is True
        handler.assert_called_once()
        assert task.run_count == 1
        assert task.last_run is not None
        assert task.last_error is None

    def test_failed_execution(self, bare_scheduler):
        handler = MagicMock(side_effect=RuntimeError("boom"))
        task = SleepTask(
            task_id="fail", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=1, handler=handler,
        )
        bare_scheduler.register_task(task)

        result = bare_scheduler.execute_task(task)

        assert result is False
        assert task.last_error == "boom"
        assert task.last_run is not None

    def test_run_count_increments(self, bare_scheduler):
        handler = MagicMock()
        task = SleepTask(
            task_id="multi", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=1, handler=handler,
        )
        bare_scheduler.register_task(task)

        bare_scheduler.execute_task(task)
        bare_scheduler.execute_task(task)
        bare_scheduler.execute_task(task)

        assert task.run_count == 3

    def test_failed_task_does_not_crash_scheduler(self, bare_scheduler):
        """A failing handler must not propagate — scheduler stays alive."""
        handler = MagicMock(side_effect=Exception("oops"))
        task = SleepTask(
            task_id="crash", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=1, handler=handler,
        )
        bare_scheduler.register_task(task)

        # Should not raise
        result = bare_scheduler.execute_task(task)
        assert result is False


# ------------------------------------------------------------------
# Status
# ------------------------------------------------------------------


class TestStatus:
    def test_status_shape(self, scheduler):
        status = scheduler.get_status()
        assert isinstance(status, list)
        assert len(status) == len(scheduler._tasks)

        for entry in status:
            assert "task_id" in entry
            assert "task_type" in entry
            assert "priority" in entry
            assert "interruptible" in entry
            assert "run_count" in entry
            assert "last_run" in entry
            assert "last_error" in entry

    def test_status_reflects_execution(self, bare_scheduler):
        handler = MagicMock()
        task = SleepTask(
            task_id="tracked", task_type="t", priority=1, interruptible=True,
            estimated_duration_seconds=1, handler=handler,
        )
        bare_scheduler.register_task(task)
        bare_scheduler.execute_task(task)

        status = bare_scheduler.get_status()
        assert status[0]["run_count"] == 1
        assert status[0]["last_run"] is not None
        assert status[0]["last_error"] is None


# ------------------------------------------------------------------
# Blueprint Validation
# ------------------------------------------------------------------


class TestBlueprintValidation:
    def test_task_registered(self, scheduler):
        """blueprint_validation must be in the default task list."""
        ids = {t.task_id for t in scheduler._tasks}
        assert "blueprint_validation" in ids

    def test_task_priority(self, scheduler):
        task = next(t for t in scheduler._tasks if t.task_id == "blueprint_validation")
        assert task.priority == 3

    def test_retired_tasks_are_gone(self, scheduler):
        """rdq1: promotion_readiness and code_review checked hand-kept
        blueprints; blueprints are generated now."""
        ids = {t.task_id for t in scheduler._tasks}
        assert not ids & {"promotion_readiness", "code_review", "auto_as_built_update",
                          "kv_cache_checkpoint"}




class TestWikiDocRegen:
    def test_task_registered_with_correct_priority(self, scheduler):
        task = next(
            (t for t in scheduler._tasks if t.task_id == "wiki_doc_regen"),
            None,
        )
        assert task is not None
        assert task.priority == 5
        assert task.task_type == "DOC_GENERATION"
        assert task.interruptible is True

    def test_atomic_write_content_correct(self, tmp_path):
        target = tmp_path / "x.md"
        SleepTaskScheduler._atomic_write(target, "hello")
        assert target.read_text() == "hello"
        assert not (tmp_path / "x.tmp").exists()

    def test_publishes_generated_pages(self, tmp_path):
        """rdq1: the wiki shows the generated pages; README becomes the index;
        pages of services that are gone are removed; unchanged ones are kept."""
        gen = tmp_path / "blueprints" / "generated"
        gen.mkdir(parents=True)
        (gen / "gaia-core.md").write_text("# gaia-core\n")
        (gen / "README.md").write_text("# index\n")
        out = tmp_path / "wiki_auto"
        out.mkdir()
        (out / "gaia-nano.md").write_text("old")
        scheduler = SleepTaskScheduler.__new__(SleepTaskScheduler)
        with patch.object(SleepTaskScheduler, "_BLUEPRINTS_DIR", str(tmp_path / "blueprints")), \
             patch.object(SleepTaskScheduler, "_WIKI_AUTO_DIR", str(out)):
            scheduler._run_wiki_doc_regen()
            assert (out / "gaia-core.md").read_text() == "# gaia-core\n"
            assert (out / "index.md").read_text() == "# index\n"
            assert not (out / "gaia-nano.md").exists()
            before = (out / "gaia-core.md").stat().st_mtime_ns
            scheduler._run_wiki_doc_regen()
            assert (out / "gaia-core.md").stat().st_mtime_ns == before

class TestP2StarvationFix:
    """samvega_introspection/samvega_kv_fold/tier5_training (P2) had no
    throttle at all, so get_next_task()'s priority-first sort meant they
    were perpetually eligible and won EVERY scheduling tick forever — the
    same starvation pattern 2wr fixed for P1, recreated for P3+ tasks.

    Confirmed live via 72h of gaia-core production logs: these three
    tasks cycled every ~2 seconds (run #780+) while penpal_review (P5),
    codemind_cycle (P4), skill_creator_cycle (P5), and doc_sentinel_*
    (P6) had ZERO run-log lines in that window — explains why the PenPal
    podcast stopped producing letters after 2026-06-07, and would have
    silently prevented 9ar0's new CodeMind capability_gap drafting path
    from ever running in production.
    """

    _HOT_P2_IDS = {"samvega_introspection", "samvega_kv_fold", "tier5_training"}

    def test_hot_p2_tasks_are_throttled(self, scheduler):
        for task in scheduler._tasks:
            if task.task_id in self._HOT_P2_IDS:
                assert task.min_interval_seconds > 0, (
                    f"{task.task_id} must be throttled — an unthrottled P2 task "
                    "is perpetually eligible and starves every P3+ task forever"
                )

    def test_p3_plus_task_can_win_once_p1_p2_are_cooling(self, scheduler):
        """Steady-state repro: P1/P2 tasks just ran (cooling), P3+ tasks
        never have. A P3+ task (e.g. codemind_cycle, penpal_review) must
        now be selectable — pre-fix this was mathematically impossible."""
        now = datetime.now(timezone.utc)
        for task in scheduler._tasks:
            if task.priority <= 2:
                task.last_run = now

        next_task = scheduler.get_next_task()

        assert next_task is not None, (
            "no task was eligible — P3+ tasks are still starved"
        )
        assert next_task.priority >= 3, (
            f"expected a P3+ task to win once P1/P2 are cooling, got "
            f"'{next_task.task_id}' (priority {next_task.priority})"
        )

    def test_codemind_cycle_specifically_can_win(self, scheduler):
        """9ar0's new capability_gap skill-drafting path lives in
        codemind_cycle (P4) — must be reachable. Cool every other task
        so codemind_cycle is the only one left eligible."""
        now = datetime.now(timezone.utc)
        for task in scheduler._tasks:
            if task.task_id != "codemind_cycle":
                task.last_run = now

        next_task = scheduler.get_next_task()

        assert next_task is not None
        assert next_task.task_id == "codemind_cycle"
