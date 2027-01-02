"""
Sleep Task Scheduler — orchestrates autonomous maintenance during SLEEPING state.

Registered tasks are executed one-at-a-time in priority order (lowest number = highest
priority), with least-recently-run selection among tasks of equal priority.

All task handlers are plain synchronous functions — the sleep cycle loop runs in a
daemon thread, not an asyncio event loop.
"""

from __future__ import annotations

import json as _json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("GAIA.SleepTaskScheduler")


class TaskInterruptedError(Exception):
    """Raised when a sleep task is interrupted by a wake signal."""


@dataclass
class SleepTask:
    """A single registerable sleep-time task."""

    task_id: str
    task_type: str
    priority: int  # 1 = highest
    interruptible: bool
    estimated_duration_seconds: int
    handler: Callable[[], Any]
    last_run: Optional[datetime] = None
    run_count: int = 0
    last_error: Optional[str] = None
    # GAIA_Project-2wr: minimum seconds between runs of THIS task. A task
    # is ineligible until `now - last_run >= min_interval_seconds`. The
    # scheduler picks the highest-priority *eligible* task, so throttling
    # hot P1 tasks lets lower-priority work (e.g. penpal_review at P5)
    # get scheduled slots. Default 0 preserves pre-fix behavior.
    min_interval_seconds: float = 0.0
    # How long its last run took: most runs find nothing to do (0.0 s), so a
    # task that is merely eligible isn't work about to start (host sleep
    # consent, 8xr4.2).
    last_elapsed_s: Optional[float] = None


# A task whose last run took at least this long does real work when it runs.
WORKING_RUN_S = 5.0


class SleepTaskScheduler:
    """Priority-based scheduler for sleep-time maintenance tasks."""

    def __init__(
        self,
        config,
        model_pool=None,
        agent_core=None,
        timeline_store=None,
    ) -> None:
        self.config = config
        self.model_pool = model_pool
        self.agent_core = agent_core
        self._timeline = timeline_store
        self._tasks: List[SleepTask] = []
        self._wake_event = threading.Event()
        # Host sleep consent (8xr4.2): after her yes, no new task starts until
        # the PC sleeps, the yes is withdrawn, or this time passes.
        self._paused_until = 0.0
        self._pause_reason = ""

        self._register_default_tasks()

    # ------------------------------------------------------------------
    # Pause (host sleep consent)
    # ------------------------------------------------------------------

    def pause(self, ttl_s: float, reason: str = "") -> float:
        """No new task starts for `ttl_s` seconds (capped at an hour). A
        running task isn't touched. Returns when the pause ends."""
        self._paused_until = time.time() + max(0.0, min(float(ttl_s), 3600.0))
        self._pause_reason = reason[:200]
        logger.info("Sleep tasks paused for %.0fs: %s", ttl_s, reason or "no reason given")
        return self._paused_until

    def resume(self) -> None:
        if getattr(self, "_paused_until", 0.0):
            logger.info("Sleep tasks resumed")
        self._paused_until, self._pause_reason = 0.0, ""

    def paused(self) -> Optional[dict]:
        until = getattr(self, "_paused_until", 0.0)
        if until and time.time() < until:
            return {"until": until, "reason": getattr(self, "_pause_reason", "")}
        return None

    def due_work(self) -> List[str]:
        """Tasks eligible now whose last run did real work (or that never ran):
        what would start next, as opposed to a task that finds nothing."""
        now = datetime.now(timezone.utc)
        out = []
        for t in self._tasks:
            if t.min_interval_seconds > 0 and t.last_run is not None \
                    and (now - t.last_run).total_seconds() < t.min_interval_seconds:
                continue
            if t.last_elapsed_s is None or t.last_elapsed_s >= WORKING_RUN_S:
                out.append(t.task_id)
        return out

    # ------------------------------------------------------------------
    # Task registration
    # ------------------------------------------------------------------

    def register_task(self, task: SleepTask) -> None:
        self._tasks.append(task)
        logger.info("Registered sleep task: %s (P%d)", task.task_id, task.priority)

    # ------------------------------------------------------------------
    # Wake signal / cooperative cancellation
    # ------------------------------------------------------------------

    def signal_wake(self) -> None:
        """Set the wake event so interruptible tasks can bail out quickly."""
        self._wake_event.set()
        logger.info("Wake event signalled — interruptible tasks will be interrupted")

    def clear_wake(self) -> None:
        """The wake was handled (she woke, or fell asleep with none pending).

        Only execute_task cleared the event, and get_next_task starts no
        task while it is set: a wake that came during a long task, or any
        message while awake, left it set, and the next sleep ran nothing
        at all (2026-11-18: asleep 40 min, 0 tasks)."""
        self._wake_event.clear()

    def check_interrupted(self) -> None:
        """Raise TaskInterruptedError if a wake signal is pending.

        Interruptible task handlers should call this at natural phase
        boundaries to cooperatively yield within ~2 seconds of a wake signal.
        """
        if self._wake_event.is_set():
            raise TaskInterruptedError("Task interrupted by wake signal")

    def _is_serene(self) -> bool:
        """Check if GAIA is in Serenity state by reading the shared flag file."""
        try:
            import json
            from pathlib import Path
            serenity_file = Path(os.getenv("SHARED_DIR", "/shared")) / "doctor" / "serenity.json"
            if serenity_file.exists():
                data = json.loads(serenity_file.read_text())
                # hktt: Serene lasts 168 h from the last passing Serenity
                # run; the file says until when, so a stale file expires here
                # even if gaia-monkey stopped rewriting it.
                until = data.get("valid_until")
                if until is not None and time.time() > float(until):
                    return False
                return bool(data.get("serene", False))
        except Exception as _ser_exc:
            logger.debug("Serenity check failed: %s", _ser_exc)
        return False

    def _run_initiative_cycle(self, **kwargs) -> None:
        """Run the autonomous initiative/goal generation cycle.

        Gated on Serenity: only runs when GAIA has proven resilience, ensuring
        autonomous goal-setting happens from a trusted cognitive baseline.
        """
        if not self._is_serene():
            logger.info("Initiative cycle: skipping — GAIA is not Serene (no passing Serenity run in the last 168 h)")
            return
        if self.agent_core is None:
            logger.warning("Initiative cycle skipped: agent_core not available")
            return

        self.check_interrupted()

        # ── Bridge capability-gap seeds → CodeMind detect queue ──
        try:
            from gaia_core.cognition.thought_seed import list_unreviewed_seeds
            from gaia_common.utils.codemind_detector import emit_detection

            for path, seed_data in list_unreviewed_seeds():
                _seed_type = seed_data.get("seed_type", "")
                if _seed_type in ("knowledge_gap", "confabulation"):
                    emit_detection(
                        source="sleep_cycle",
                        issue_type="capability_gap",
                        file_path="knowledge/awareness/operational/architecture_facts.md",
                        description=seed_data.get("seed", ""),
                        severity="info",
                        metadata={"seed_file": str(path)},
                    )
                    logger.info("Initiative cycle: bridged seed → CodeMind detect queue: %s", path.name)
                elif _seed_type == "inference_failure":
                    emit_detection(
                        source="sleep_cycle",
                        issue_type="inference_failure",
                        file_path="",
                        description=seed_data.get("seed", ""),
                        severity="warn",
                        metadata={"seed_file": str(path)},
                    )
                    logger.info("Initiative cycle: bridged inference_failure seed → CodeMind: %s", path.name)
        except Exception as exc:
            logger.warning("Initiative cycle: seed→CodeMind bridge failed: %s", exc)

        try:
            # AgentCore owns the initiative engine logic
            if hasattr(self.agent_core, "run_initiative_cycle"):
                self.agent_core.run_initiative_cycle()
                logger.info("Autonomous initiative cycle completed.")
            else:
                logger.warning("Initiative cycle skipped: AgentCore lacks run_initiative_cycle method")
        except Exception as exc:
            logger.error(f"Initiative cycle failed: {exc}", exc_info=True)

    def _register_default_tasks(self) -> None:
        """Register built-in maintenance tasks."""

        self.register_task(SleepTask(
            task_id="conversation_curation",
            task_type="conversation_curation",
            priority=1,
            interruptible=True,
            estimated_duration_seconds=60,
            handler=self._run_conversation_curation,
            min_interval_seconds=300,
        ))

        self.register_task(SleepTask(
            task_id="samvega_introspection",
            task_type="REFLECTIVE_MEMORY",
            priority=2,
            interruptible=True,
            estimated_duration_seconds=120,
            handler=self._run_samvega_introspection,
            # o9dh: unthrottled P2 tasks are ALWAYS eligible, so
            # get_next_task()'s priority-first sort meant this (with
            # samvega_kv_fold/tier5_training below) won every single tick,
            # forever — the exact starvation pattern 2wr fixed for P1
            # tasks, just recreated here for P3+ (confirmed live: 72h of
            # logs showed this task at run #780+ while penpal_review,
            # codemind_cycle, skill_creator_cycle, and doc_sentinel_* had
            # ZERO runs). 120s matches its own cost (mostly a fast no-op
            # when the artifact queue is empty) while actually giving
            # lower-priority tasks a slot.
            min_interval_seconds=120,
        ))

        self.register_task(SleepTask(
            task_id="samvega_kv_fold",
            task_type="REFLECTIVE_MEMORY",
            priority=2,
            interruptible=True,
            estimated_duration_seconds=30,
            handler=self._run_samvega_kv_fold,
            min_interval_seconds=120,
        ))

        # dcrs/p3ta (2026-11-20): her own gap -> study -> train -> eval loop;
        # activation waits for Azrael's authenticator code
        self.register_task(SleepTask(
            task_id="self_improve",
            task_type="SELF_IMPROVEMENT",
            priority=4,
            interruptible=False,
            estimated_duration_seconds=120,
            handler=self._run_self_improve,
            min_interval_seconds=900,
        ))

        self.register_task(SleepTask(
            task_id="tier5_training",
            task_type="RETRAINABLE_MEMORY",
            priority=2,
            interruptible=False,
            estimated_duration_seconds=30,
            handler=self._run_tier5_training,
            min_interval_seconds=300,
        ))

        self.register_task(SleepTask(
            task_id="docs_maintenance",
            task_type="DOCS_MAINTENANCE",
            priority=2,
            interruptible=True,
            estimated_duration_seconds=60,
            handler=self._run_docs_maintenance,
            min_interval_seconds=600,
        ))

        self.register_task(SleepTask(
            task_id="blueprint_validation",
            task_type="blueprint_validation",
            priority=3,
            interruptible=True,
            estimated_duration_seconds=420,
            handler=self._run_blueprint_validation,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=1800,
        ))

        self.register_task(SleepTask(
            task_id="code_evolution",
            task_type="code_evolution",
            priority=3,
            interruptible=True,
            estimated_duration_seconds=30,
            handler=self._run_code_evolution,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=600,
        ))

        self.register_task(SleepTask(
            task_id="knowledge_research",
            task_type="KNOWLEDGE_ACQUISITION",
            priority=4,
            interruptible=True,
            estimated_duration_seconds=180,
            handler=self._run_knowledge_research,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=1800,
        ))

        self.register_task(SleepTask(
            task_id="knowledge_ingestion",
            task_type="KNOWLEDGE_INGESTION",
            priority=4,
            interruptible=True,
            estimated_duration_seconds=300,
            handler=self._run_knowledge_ingestion,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        # Session hygiene — archive stale sessions to prevent retrieval
        # from surfacing old-model conversations into new ones.
        # Self-throttled via min_run_interval_h (default weekly).
        self.register_task(SleepTask(
            task_id="session_hygiene",
            task_type="MEMORY_HYGIENE",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=15,
            handler=self._run_session_hygiene,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        # Self-narrative journal writer — synthesizes recent activity into
        # a first-person entry. Self-throttled via activity threshold +
        # 24h backstop, so wiring it into every sleep cycle is safe.
        self.register_task(SleepTask(
            task_id="journal_write",
            task_type="REFLECTIVE_MEMORY",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=45,
            handler=self._run_journal_write,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        # Journal re-reading + inspired reflection — Phase B of vam.
        # Samples K past entries (significance-weighted), asks the writer
        # model for a NEW reflection inspired by them. Self-throttled
        # weekly + min-entries floor, so wiring it every cycle is safe.
        self.register_task(SleepTask(
            task_id="journal_reflection",
            task_type="REFLECTIVE_MEMORY",
            priority=6,
            interruptible=True,
            estimated_duration_seconds=60,
            handler=self._run_journal_reflection,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        self.register_task(SleepTask(
            task_id="wiki_doc_regen",
            task_type="DOC_GENERATION",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=30,
            handler=self._run_wiki_doc_regen,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        self.register_task(SleepTask(
            task_id="adversarial_resilience_drill",
            task_type="RESILIENCE_DRILL",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=120,
            handler=self._run_adversarial_resilience_drill,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        self.register_task(SleepTask(
            task_id="initiative_cycle",
            task_type="AUTONOMOUS_GOAL_GEN",
            priority=3,
            interruptible=True,
            estimated_duration_seconds=60,
            handler=self._run_initiative_cycle,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=900,
        ))

        self.register_task(SleepTask(
            task_id="penpal_review",
            task_type="PENPAL",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=120,
            handler=self._run_penpal_review,
            # 2wr: NotebookLM episodes come out at most once an hour; no
            # point checking more often. The throttle also keeps the
            # task from monopolizing a sleep slot in burst rotations.
            min_interval_seconds=3600,
        ))

        # GAIA_Project-99z: skill_creator cycle. Scans the failure log
        # (5qy Phase 1), drafts SKILL.md stubs for patterns above the
        # threshold via Prime (45i creative_generation route). Throttled
        # to 12 hours — failure patterns accumulate over days, no point
        # checking more often. Skipped silently if Prime is unreachable
        # (handler falls back to deterministic body).
        self.register_task(SleepTask(
            task_id="skill_creator_cycle",
            task_type="SELF_IMPROVE",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=180,
            handler=self._run_skill_creator_cycle,
            min_interval_seconds=12 * 3600,
        ))

        # GAIA_Project-6afh: memory palace lifecycle. Pinned memories and
        # permanent wings stay forever; the rest move to the palace archive
        # once unused (still searchable on request, not in everyday recall).
        # prip: also merges duplicate lookups, re-checks a few stale ones
        # she uses (≤5 web searches, leaving budget for conversation) and
        # refreshes the bake-candidate list. Once a day is plenty.
        self.register_task(SleepTask(
            task_id="memory_lifecycle",
            task_type="MEMORY",
            priority=6,
            interruptible=True,
            estimated_duration_seconds=10,
            handler=self._run_memory_lifecycle,
            min_interval_seconds=24 * 3600,
        ))

        # DocSentinel — living documentation (Phase 6)
        self.register_task(SleepTask(
            task_id="doc_sentinel_glossary",
            task_type="DOC_SENTINEL",
            priority=6,
            interruptible=True,
            estimated_duration_seconds=15,
            handler=self._run_doc_sentinel_glossary,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        self.register_task(SleepTask(
            task_id="doc_sentinel_catalog",
            task_type="DOC_SENTINEL",
            priority=6,
            interruptible=True,
            estimated_duration_seconds=10,
            handler=self._run_doc_sentinel_catalog,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=3600,
        ))

        self.register_task(SleepTask(
            task_id="curriculum_training",
            task_type="CURRICULUM_SYNC",
            priority=3,
            interruptible=True,
            estimated_duration_seconds=300,
            handler=self._run_curriculum_sync,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=1800,
        ))

        self.register_task(SleepTask(
            task_id="codemind_cycle",
            task_type="CODEMIND",
            priority=4,
            interruptible=True,
            estimated_duration_seconds=180,
            handler=self._run_codemind_cycle,
            # o9dh: was unthrottled -- part of the same starvation bug
            min_interval_seconds=1800,
        ))

        # a0aw.4: she reads her own turns against her troubleshooting playbooks
        # and files what went wrong (Notice -> Match -> Record in one pass).
        # SELF_REVIEW_ENABLED=0 turns it off.
        if os.environ.get("SELF_REVIEW_ENABLED", "1") != "0":
            self.register_task(SleepTask(
                task_id="self_review",
                task_type="SELF_IMPROVE",
                priority=4,
                interruptible=True,
                estimated_duration_seconds=300,
                handler=self._run_self_review,
                min_interval_seconds=4 * 3600,
            ))

        # aidw.7: she works through her ledger of mistakes (Samvega findings):
        # a lesson, an issue for the self-repair loop, or a dismissal; then a
        # replay of the original question verifies it. SAMVEGA_REVIEW_ENABLED=0
        # turns it off.
        # 2nzm.4: drill sessions out of her session store, and one Simon Says
        # run reviewed knowingly, as a drill.
        self.register_task(SleepTask(
            task_id="drill_review",
            task_type="SELF_IMPROVE",
            priority=5,
            interruptible=True,
            estimated_duration_seconds=120,
            handler=self._run_drill_review,
            min_interval_seconds=3 * 3600,
        ))
        if os.environ.get("SAMVEGA_REVIEW_ENABLED", "1") != "0":
            self.register_task(SleepTask(
                task_id="samvega_review",
                task_type="SELF_IMPROVE",
                priority=4,
                interruptible=True,
                estimated_duration_seconds=300,
                handler=self._run_samvega_review,
                min_interval_seconds=2 * 3600,
            ))

        # a0aw.9: she looks into an open issue that names no place yet (her
        # playbook's "Find it" steps, search and read over the candidate code)
        # and notes where the bug is, for CodeMind. ISSUE_INVESTIGATION_ENABLED=0
        # turns it off.
        if os.environ.get("ISSUE_INVESTIGATION_ENABLED", "1") != "0":
            self.register_task(SleepTask(
                task_id="issue_investigation",
                task_type="SELF_IMPROVE",
                priority=4,
                interruptible=True,
                estimated_duration_seconds=240,
                handler=self._run_issue_investigation,
                min_interval_seconds=4 * 3600,
            ))

        # gjuh.3: the outcome ledger grouped into patterns (code counts, no
        # model): what she did, how it turned out, how often, how recently.
        # PATTERN_MINING_ENABLED=0 turns it off.
        if os.environ.get("PATTERN_MINING_ENABLED", "1") != "0":
            self.register_task(SleepTask(
                task_id="pattern_mining",
                task_type="MEMORY",
                priority=5,
                interruptible=True,
                estimated_duration_seconds=5,
                handler=self._run_pattern_mining,
                min_interval_seconds=6 * 3600,
            ))
        # gjuh.9: the system wing's digest (errors by kind, gear shifts, the
        # doctor's alarms, whether her open issues' errors still happen).
        # SYSTEM_DIGEST_ENABLED=0 turns it off.
        if os.environ.get("SYSTEM_DIGEST_ENABLED", "1") != "0":
            self.register_task(SleepTask(
                task_id="system_digest",
                task_type="MEMORY",
                priority=5,
                interruptible=True,
                estimated_duration_seconds=5,
                handler=self._run_system_digest,
                min_interval_seconds=3 * 3600,
            ))

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------

    def get_next_task(self) -> Optional[SleepTask]:
        """Return the highest-priority, least-recently-run *eligible* task.

        GAIA_Project-2wr: a task is eligible only if its min_interval_seconds
        has elapsed since its last run. Without throttles, hot P1 tasks
        (kv_cache_checkpoint, etc.) cycled every ~6s and starved every
        P2+ task — penpal_review (P5) accumulated 0 runs while P1 tasks
        each hit 15,000+. Throttling P1 tasks gives lower-priority work
        slots when nothing high-priority is due.
        """
        # GAIA_Project-61i: maintenance mode = quiet machine. While the operator
        # has GAIA parked for maintenance, run NO background cognition — the
        # scheduler previously kept firing LLM tasks on Core's CPU GGUF (~50% of
        # cores), starving foreground apps (e.g. a game) and corrupting battery
        # runs. is_maintenance_active() reads /shared/maintenance_mode.json,
        # which gaia-doctor sets on /maintenance/enter.
        try:
            from gaia_common.utils.maintenance import is_maintenance_active
            if is_maintenance_active():
                return None
        except Exception:
            pass
        # r2kn: a pending wake signal means the user is (re)engaging — don't
        # start another task just to interrupt it seconds later. execute_task
        # clears the event on start, so without this gate a queued wake could
        # be swallowed by the next task instead of transitioning to WAKING.
        if self._wake_event.is_set():
            return None
        if self.paused():
            return None
        if not self._tasks:
            return None

        now = datetime.now(timezone.utc)

        def _eligible(t: SleepTask) -> bool:
            if t.min_interval_seconds <= 0 or t.last_run is None:
                return True
            elapsed = (now - t.last_run).total_seconds()
            return elapsed >= t.min_interval_seconds

        eligible = [t for t in self._tasks if _eligible(t)]
        if not eligible:
            return None

        # Sort by (priority ASC, last_run ASC nulls-first)
        epoch = datetime.min.replace(tzinfo=timezone.utc)
        candidates = sorted(
            eligible,
            key=lambda t: (t.priority, t.last_run or epoch),
        )
        return candidates[0]

    def execute_task(self, task: SleepTask) -> bool:
        """Execute a task handler. Returns True on success."""
        logger.info("Starting sleep task: %s", task.task_id)
        # Clear wake event before each task so stale signals don't
        # immediately abort the next task.
        self._wake_event.clear()
        start = time.monotonic()
        try:
            from gaia_core.models.vllm_remote_model import no_wake
            from gaia_core.utils.generation_stream_logger import generation_source
            # A sleep task never wakes her (gi-2d8e35).
            with generation_source(f"sleep:{task.task_id}"), no_wake():
                task.handler()
            elapsed = time.monotonic() - start
            task.last_run = datetime.now(timezone.utc)
            task.last_elapsed_s = elapsed
            task.run_count += 1
            task.last_error = None
            logger.info("Completed %s in %.1fs (run #%d)", task.task_id, elapsed, task.run_count)
            self._emit_task_exec(task.task_id, task.task_type, elapsed, True)
            return True
        except TaskInterruptedError:
            elapsed = time.monotonic() - start
            task.last_run = datetime.now(timezone.utc)
            task.last_elapsed_s = elapsed
            task.run_count += 1
            task.last_error = None  # Not a failure
            logger.info(
                "Task %s interrupted by wake signal after %.1fs (run #%d)",
                task.task_id, elapsed, task.run_count,
            )
            self._emit_task_exec(task.task_id, task.task_type, elapsed, True, "interrupted_by_wake")
            return True
        except Exception as exc:
            elapsed = time.monotonic() - start
            task.last_run = datetime.now(timezone.utc)
            task.last_elapsed_s = elapsed
            task.last_error = str(exc)
            logger.error("Task %s failed after %.1fs: %s", task.task_id, elapsed, exc, exc_info=True)
            self._emit_task_exec(task.task_id, task.task_type, elapsed, False, str(exc))
            return False

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_status(self) -> List[Dict[str, Any]]:
        return [
            {
                "task_id": t.task_id,
                "task_type": t.task_type,
                "priority": t.priority,
                "interruptible": t.interruptible,
                "run_count": t.run_count,
                "last_run": t.last_run.isoformat() if t.last_run else None,
                "last_elapsed_s": t.last_elapsed_s,
                "last_error": t.last_error,
            }
            for t in self._tasks
        ]

    # ------------------------------------------------------------------
    # Built-in task handlers
    # ------------------------------------------------------------------

    def _run_journal_write(self, **kwargs) -> None:
        """Synthesize a first-person journal entry from recent activity.

        Self-throttled: the writer's maybe_write_journal_entry() checks
        activity-threshold + 24h backstop scheduling state and no-ops
        if neither is met. Safe to wire into every sleep cycle.
        """
        try:
            from gaia_core.memory.journal_writer import maybe_write_journal_entry
            entry = maybe_write_journal_entry(
                model_pool=self.model_pool,
                config=self.config,
            )
            if entry is not None:
                logger.info(
                    "journal_write: persisted %s (significance=%d, tags=%s)",
                    entry.id, entry.significance, entry.tags,
                )
        except Exception:
            logger.exception("journal_write failed (non-fatal)")

    def _run_journal_reflection(self, **kwargs) -> None:
        """Re-read K past entries and write a new reflection inspired by them.

        Self-throttled: the reflector's maybe_write_reflection_entry()
        checks weekly cadence + minimum-entries floor and no-ops unless
        both gates pass. Safe to wire into every sleep cycle.
        """
        try:
            from gaia_core.memory.journal_reflector import maybe_write_reflection_entry
            entry = maybe_write_reflection_entry(
                model_pool=self.model_pool,
                config=self.config,
            )
            if entry is not None:
                logger.info(
                    "journal_reflection: persisted %s (significance=%d, inspired_by=%s)",
                    entry.id, entry.significance, entry.inspired_by,
                )
        except Exception:
            logger.exception("journal_reflection failed (non-fatal)")

    def _run_session_hygiene(self, **kwargs) -> None:
        """Archive stale sessions to prevent temporal cognitive dissonance.

        Self-throttled via min_run_interval_h (default 168h = weekly), so
        wiring it into the every-cycle scheduler is fine — the actual
        archival only fires on a configured cadence.
        """
        try:
            from gaia_core.memory.session_hygiene import run_hygiene
            result = run_hygiene(self.config)
            if result.get("skipped"):
                logger.debug("session_hygiene: %s", result["skipped"])
            elif result.get("archived"):
                logger.info("session_hygiene: archived %d sessions, kept %d (sessions.json %.1f MB)",
                            result.get("archived", 0), result.get("keep", 0),
                            result.get("new_size_mb", 0))
        except Exception:
            logger.exception("session_hygiene failed (non-fatal)")

    def _run_conversation_curation(self, **kwargs) -> None:
        """Curate recent session conversations for the knowledge base."""
        from gaia_core.cognition.conversation_curator import ConversationCurator
        from gaia_core.memory.session_manager import SessionManager

        curator = ConversationCurator()
        session_manager = SessionManager(self.config)

        # Curate all active sessions that have enough messages
        curated = 0
        for sid, session in session_manager.sessions.items():
            self.check_interrupted()
            if session.history:
                if curator.curate(sid, session.history):
                    curated += 1

        logger.info("Conversation curation: %d sessions curated", curated)

        # Validate vector embeddings — refresh stale indices
        try:
            self.check_interrupted()
            study_endpoint = os.environ.get("STUDY_ENDPOINT", "http://gaia-study:8766")
            from urllib.request import Request, urlopen
            import json as _j2

            for kb_name in ("system", "blueprints", "dnd_campaign"):
                try:
                    status_req = Request(f"{study_endpoint}/index/{kb_name}/status")
                    with urlopen(status_req, timeout=5) as resp:
                        status = _j2.loads(resp.read().decode())
                    doc_count = status.get("doc_count", 0)
                    if doc_count == 0:
                        logger.info("Embedding validation: %s has 0 docs, triggering rebuild", kb_name)
                        build_req = Request(
                            f"{study_endpoint}/index/build",
                            data=_j2.dumps({"knowledge_base_name": kb_name}).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        with urlopen(build_req, timeout=10) as resp:
                            _j2.loads(resp.read().decode())
                except Exception:
                    logger.debug("Embedding validation for %s failed", kb_name, exc_info=True)
        except Exception:
            logger.debug("Embedding validation skipped", exc_info=True)

    def _run_docs_maintenance(self, **kwargs) -> None:
        """Detect stale documentation and draft update suggestions.

        Lightweight task: queries doctor dissonance, checks git for recent
        changes vs doc mtimes, and saves draft suggestions to /shared/docs_drafts/.
        Uses Core on CPU if available for LLM-assisted summaries; falls back to
        structured notes if no model is loaded.
        """
        try:
            from gaia_core.cognition.sleep_tasks.docs_maintenance import run_docs_maintenance
            result = run_docs_maintenance(
                config=self.config,
                model_pool=self.model_pool,
                check_interrupted=self.check_interrupted,
            )
            n_stale = len(result.get("stale_files", []))
            n_drafts = len(result.get("drafts", []))
            logger.info("Docs maintenance: %d stale files, %d drafts saved", n_stale, n_drafts)
        except TaskInterruptedError:
            raise
        except ImportError:
            logger.debug("docs_maintenance module not available, skipping")
        except Exception as e:
            logger.error("Docs maintenance failed: %s", e, exc_info=True)

    def _run_knowledge_ingestion(self, **kwargs) -> None:
        """Ingest MIT OCW content through CFR compression into curriculum pairs.

        Fetches course pages, compresses via CFR (falls back to raw text),
        generates QLoRA training pairs, deduplicates, and queues candidates
        for the next training cycle. No GPU needed.
        """
        try:
            from gaia_core.cognition.sleep_tasks.knowledge_ingestion import run_knowledge_ingestion
            result = run_knowledge_ingestion(
                config=self.config,
                model_pool=self.model_pool,
                check_interrupted=self.check_interrupted,
            )
            total_pairs = result.get("total_pairs", 0)
            n_courses = len(result.get("courses", []))
            logger.info("Knowledge ingestion: %d pairs from %d courses", total_pairs, n_courses)
        except TaskInterruptedError:
            raise
        except ImportError:
            logger.debug("knowledge_ingestion module not available, skipping")
        except Exception as e:
            logger.error("Knowledge ingestion failed: %s", e, exc_info=True)

    def _run_blueprint_validation(self, **kwargs) -> None:
        """Keep the blueprint index fresh and check the code-architect corpus.

        Blueprints are generated from the code (scripts/generate_inventory.py,
        rdq1, 2026-12-01), so there are no hand-written claims left to check
        against the source: the YAML pre-check and the .md fact check that
        used to run here reported the same 13 mismatches every cycle.
        """
        self._check_code_architect_corpus()
        self.check_interrupted()
        self._rebuild_blueprint_embeddings()

    def _run_curriculum_sync(self, **kwargs) -> None:
        """Sync blueprints → curriculum, then trigger incremental QLoRA training."""
        try:
            from gaia_core.cognition.curriculum_sync import sync_curriculum
        except ImportError:
            logger.debug("curriculum_sync module not available, skipping")
            return

        result = sync_curriculum()
        logger.info(
            "Curriculum sync: %d blueprints changed, %d new pairs",
            result["changed_count"], result["new_pairs"],
        )

        if not result["trigger_training"]:
            return

        self.check_interrupted()

        # Find existing adapter to resume from
        adapter_base = Path("/models/lora_adapters/tier1_global")
        existing_adapter = None
        for candidate_name in ("gaia_persona_v1", "gaia_identity"):
            candidate_path = adapter_base / candidate_name
            if (candidate_path / "adapter_config.json").exists():
                existing_adapter = str(candidate_path)
                break

        # Trigger incremental training via gaia-study
        train_jsonl = result["train_jsonl"]
        study_url = os.getenv("STUDY_ENDPOINT", "http://gaia-study:8766")
        payload = {
            "adapter_name": "gaia_persona_v1",
            "documents": [train_jsonl],
            "tier": 1,
            "pillar": "identity",
            "description": "Incremental blueprint→curriculum training",
            "max_steps": 50,
            "resume_from": existing_adapter,
            "tags": ["curriculum_sync", "incremental"],
        }

        from gaia_common.utils.training_gate import auto_training_enabled
        if not auto_training_enabled("curriculum-sync training"):
            return

        try:
            import urllib.request
            import urllib.error
            req = urllib.request.Request(
                f"{study_url}/study/start",
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp_data = _json.loads(resp.read().decode())
                logger.info("Triggered incremental training: %s", resp_data)
        except urllib.error.HTTPError as e:
            if e.code == 409:
                logger.info("Training already in progress, skipping curriculum trigger")
            else:
                logger.warning("Failed to trigger curriculum training: %s %s", e.code, e.reason)
        except Exception as e:
            logger.warning("Could not reach gaia-study for curriculum training: %s", e)

    def _rebuild_blueprint_embeddings(self) -> None:
        """Rebuild the vector index for all blueprint documents."""
        try:
            from gaia_common.utils.vector_indexer import VectorIndexer

            VectorIndexer._instances.pop("blueprints", None)
            indexer = VectorIndexer.instance("blueprints")
            indexer.build_index_from_docs(chunk_size=1024, chunk_overlap=128)
            logger.info(
                "Blueprint embeddings rebuilt: %d chunks indexed",
                len(indexer.index.get("docs", [])),
            )
        except Exception:
            logger.error("Failed to rebuild blueprint embeddings", exc_info=True)

    @property
    def _CORPUS_DIR(self) -> str:
        return str(Path(self.config.KNOWLEDGE_DIR) / "curricula" / "code-architect")

    def _knowledge_path(self, path: str) -> str:
        """A knowledge-tree path as an absolute one under KNOWLEDGE_DIR.

        bits: detections carry "knowledge/awareness/…" relative paths, and the
        process cwd is /app — so capability-gap notes were appended to a stray
        /app/knowledge/ inside the container, lost on recreate, instead of the
        mounted /knowledge tree."""
        p = Path(path)
        if p.is_absolute():
            return str(p)
        if p.parts and p.parts[0] == "knowledge":
            p = Path(*p.parts[1:])
        return str(Path(self.config.KNOWLEDGE_DIR) / p)

    @property
    def _PRIME_MD(self) -> str:
        return str(Path(self.config.SHARED_DIR) / "self_model" / "prime.md")

    _MIN_CORPUS_SIZE = 50
    _MIN_FORWARD_RATIO = 0.15

    def _check_code_architect_corpus(self) -> None:
        """Check code-architect training corpus readiness and log to prime.md."""
        try:
            pairs_dir = Path(self._CORPUS_DIR) / "pairs"
            if not pairs_dir.exists():
                return

            pair_files = list(pairs_dir.glob("*.json"))
            total = len(pair_files)
            if total == 0:
                return

            forward_count = 0
            for pf in pair_files:
                try:
                    data = _json.loads(pf.read_text(encoding="utf-8"))
                    if data.get("pair_type") == "forward":
                        forward_count += 1
                except Exception:
                    continue

            forward_ratio = forward_count / total if total else 0.0

            # Check if adapter already exists
            adapter_dir = Path("/shared/adapters/code-architect")
            adapter_exists = adapter_dir.exists() and any(adapter_dir.iterdir()) if adapter_dir.exists() else False

            if total >= self._MIN_CORPUS_SIZE and forward_ratio >= self._MIN_FORWARD_RATIO:
                if not adapter_exists:
                    note = (
                        f"code-architect corpus has reached training threshold "
                        f"({total} pairs: {total - forward_count} retroactive, {forward_count} forward). "
                        f"Forward pair ratio: {forward_ratio:.0%}. "
                        f"Recommend triggering training via promote_pipeline.sh --qlora --adapter code-architect"
                    )
                    self._append_prime_note(note, high_priority=True)
                    logger.info("Code-architect corpus ready: %s", note)
            elif total >= self._MIN_CORPUS_SIZE and forward_ratio < self._MIN_FORWARD_RATIO:
                needed = max(1, int(self._MIN_CORPUS_SIZE * self._MIN_FORWARD_RATIO) - forward_count)
                note = (
                    f"code-architect corpus size sufficient ({total} pairs) but forward pair ratio "
                    f"too low ({forward_ratio:.0%} < 15%). Need {needed} more forward pairs before training."
                )
                self._append_prime_note(note, high_priority=False)
                logger.info("Code-architect corpus: %s", note)
            else:
                logger.debug(
                    "Code-architect corpus: %d/%d pairs (%d forward)",
                    total, self._MIN_CORPUS_SIZE, forward_count,
                )

        except Exception:
            logger.debug("Code-architect corpus check skipped", exc_info=True)

    def _append_prime_note(self, note: str, high_priority: bool = False) -> None:
        """Append a timestamped note to prime.md (best-effort)."""
        try:
            prime_path = Path(self._PRIME_MD)
            if not prime_path.parent.exists():
                return

            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            prefix = "[HIGH PRIORITY] " if high_priority else ""
            entry = f"\n\n### {prefix}Sleep Cycle Note ({timestamp})\n{note}\n"

            with open(prime_path, "a", encoding="utf-8") as f:
                f.write(entry)
        except Exception:
            logger.debug("Failed to append to prime.md", exc_info=True)

    # ------------------------------------------------------------------
    # penpal_review (PENPAL) — NotebookLM podcast review cycle
    # ------------------------------------------------------------------

    def _run_penpal_review(self, **kwargs) -> None:
        """Review new NotebookLM podcast episodes and generate responses.

        The penpal protocol: GAIA reviews what the podcast hosts said about her,
        responds with her perspective, and proposes topics for the next episode.

        GAIA_Project-2wr: the serenity gate was removed here. Penpal is
        scheduled I/O (download + transcribe + LLM response + post note)
        — not autonomous goal-setting. The gate's intent (block flaky
        cognition) doesn't apply; it just silenced the task forever
        while serenity stayed at 0.0. The task now runs whenever the
        scheduler picks it (throttled to 1/hour via min_interval_seconds).
        """
        try:
            from gaia_core.cognition.penpal_protocol import run_penpal_cycle
            result = run_penpal_cycle()
            if result.get("reviewed", 0) > 0:
                logger.info("Penpal: reviewed %d episodes", result["reviewed"])
            elif result.get("awaiting_transcript"):
                logger.info("Penpal: %d episode(s) waiting for a transcript in /shared/penpal/transcripts",
                            result["awaiting_transcript"])
            else:
                logger.info("Penpal: no new episodes (last_check now)")
        except Exception as e:
            logger.warning("Penpal review failed: %s", e)

    def _run_memory_lifecycle(self, **kwargs) -> None:
        """Maintain the memory palace (6afh, prip). The palace lives in
        gaia-mcp, so the work runs there:
          1. re-check stale/disputed lookups she uses (a few web searches,
             within the search budget),
          2. sweep: merge duplicate lookups, archive unused memories, refresh
             the bake-candidate list."""
        from gaia_core.utils import mcp_client
        try:
            raw = mcp_client.call_jsonrpc("palace_lookup_revalidate", {"limit": 5})
            inner = raw.get("response", raw) if isinstance(raw, dict) else {}
            res = inner.get("result", inner) if isinstance(inner, dict) else {}
            if isinstance(res, dict) and res.get("candidates"):
                logger.info("Memory lifecycle: re-checked %d stale lookup(s), %d refreshed, %d deferred",
                            len(res.get("checked") or []), len(res.get("refreshed") or []),
                            len(res.get("deferred") or []))
        except Exception as e:
            # Re-checking is optional; the sweep still runs.
            logger.warning("Memory lifecycle re-check failed: %s", e)
        try:
            self._check_told_facts(mcp_client)
        except Exception as e:
            logger.warning("Told-fact check failed: %s", e)
        try:
            self._mine_tool_gaps()
        except Exception as e:
            logger.warning("Tool-gap mining failed: %s", e)
        try:
            raw = mcp_client.call_jsonrpc("palace_lifecycle_sweep", {})
            inner = raw.get("response", raw) if isinstance(raw, dict) else {}
            res = inner.get("result", inner) if isinstance(inner, dict) else {}
            if not isinstance(res, dict) or "archived" not in res:
                logger.warning("Memory lifecycle: unexpected sweep reply: %s", str(raw)[:200])
                return
            lookups = res.get("lookups") or {}
            logger.info("Memory lifecycle: archived %d palace memorie(s) and %d lookup(s); "
                        "merged %d duplicate lookup(s); %s lookups active (%s pinned); "
                        "%s bake candidate(s)%s",
                        len(res.get("archived") or []), len(lookups.get("archived") or []),
                        len(lookups.get("merged") or []),
                        lookups.get("active", "?"), lookups.get("pinned", "?"),
                        lookups.get("bake_candidates", "?"),
                        f"; errors: {res['errors']}" if res.get("errors") else "")
        except Exception as e:
            logger.warning("Memory lifecycle sweep failed: %s", e)

    def _mine_tool_gaps(self) -> None:
        """What she keeps reaching for and can't do, for the architect to
        decide on. Nothing changes here (yi22)."""
        from gaia_common.utils import tool_gaps
        from gaia_common.utils.domain_tools import DOMAIN_TOOLS, validate_domain_call
        from gaia_core.cognition import outcome_ledger

        def is_known(tool: str, verb: str) -> bool:
            try:
                validate_domain_call(tool, verb)
                return True
            except ValueError:
                return False

        path = outcome_ledger.ledger_path()
        new = tool_gaps.refresh(tool_gaps.mine(tool_gaps._rows([f"{path}.1", path]), is_known), DOMAIN_TOOLS)
        if new:
            logger.info("Tool gaps: %d new proposal(s) await the architect", new)

    def _check_told_facts(self, mcp_client) -> None:
        """Look for independent evidence on what she has been told (aym9)."""
        from gaia_core.cognition.told_fact_checker import check_told_facts

        def call(method: str, params: dict) -> dict:
            raw = mcp_client.call_jsonrpc(method, params)
            inner = raw.get("response", raw) if isinstance(raw, dict) else {}
            res = inner.get("result", inner) if isinstance(inner, dict) else {}
            if not raw.get("ok", True):
                return {"ok": False, "error": raw.get("error", "call failed")}
            return res if isinstance(res, dict) else {}

        def generate(messages: list) -> str:
            model = self.model_pool.acquire_model("core")
            try:
                out = model.create_chat_completion(messages=messages, max_tokens=14, temperature=0.0,
                                                   chat_template_kwargs={"enable_thinking": False})
                return out["choices"][0]["message"]["content"] or ""
            finally:
                self.model_pool.release_model("core")

        check_told_facts(call, generate)

    # ------------------------------------------------------------------
    # skill_creator_cycle (SELF_IMPROVE) — auto-draft skills from failures
    # ------------------------------------------------------------------

    def _run_skill_creator_cycle(self, **kwargs) -> None:
        """Scan the failure log; for patterns above threshold, draft a
        SKILL.md via Prime (or deterministic fallback).

        GAIA_Project-99z (Phase 2 of 5qy). Pulls together:
          - skill_failures.find_patterns_above_threshold (5qy P1)
          - creative_generation_grounded (45i) via skill_llm_body
          - SkillGateway reload trigger so newly-drafted skills enter
            the registry on the next reload cycle
        """
        try:
            from gaia_core.cognition.skill_llm_body import run_skill_creator_cycle
            # gaia-mcp's skill gateway notices new skill files itself (it
            # rescans at most once a minute); the old reload POST went to a
            # route gaia-mcp never served (rdq1.5).
            result = run_skill_creator_cycle(
                threshold=3,
                window_hours=7 * 24,
                use_llm=True,
                reload_url=None,
            )
            if result.get("drafted", 0) > 0:
                logger.info(
                    "skill_creator_cycle: drafted %d auto-skill(s), reloaded=%s",
                    result["drafted"], result.get("reloaded"),
                )
            else:
                logger.debug("skill_creator_cycle: no patterns above threshold")
        except Exception as e:
            logger.warning("skill_creator_cycle failed: %s", e)

    # ------------------------------------------------------------------
    # codemind_cycle (CODEMIND) — autonomous code self-improvement
    # ------------------------------------------------------------------

    def _run_self_review(self, **kwargs) -> None:
        """a0aw.4: review her turns since the last review and file what went wrong."""
        from pathlib import Path
        from gaia_common.utils.logging_setup import log_service_name
        from gaia_core.cognition.self_review import model_generator, run_self_review
        if self.model_pool is None:
            logger.info("self_review skipped: no model pool")
            return
        result = run_self_review(
            model_generator(self.model_pool),
            # ba6o: a candidate logs as gaia-core-candidate; it reviews its own turns.
            log_file=Path(os.environ.get("GAIA_CORE_LOG") or f"/logs/{log_service_name('gaia-core')}.log"),
            history_dir=Path(os.environ.get("GAIA_CHAT_HISTORY_DIR", "/logs/chat_history")),
            skills_dir=Path(os.environ.get("GAIA_SKILLS_DIR", "/knowledge/skills")),
            check_interrupted=self.check_interrupted,
        )
        logger.info("self_review: %s", {k: v for k, v in result.items() if k != "refused"})

    def _run_drill_review(self, **kwargs) -> None:
        """2nzm.4: archive drill sessions, then review one Simon Says run."""
        from gaia_core.cognition import drill_review
        from gaia_core.cognition.self_review import chat_generator
        try:
            from gaia_core.memory.drill_archive import archive_drill_sessions
            sm = getattr(getattr(self, "agent_core", None), "session_manager", None) or getattr(self, "session_manager", None)
            if sm is not None:
                logger.info("drill archive: %s", archive_drill_sessions(sm, idle_s=600))
                # Replays, diagnostics and tests from before tests had a scratch store:
                # sessions no person is in (tzaa)
                from pathlib import Path
                from gaia_common.utils.drill import DRILL_PREFIXES, MACHINE_PREFIXES
                logger.info("machine-session archive: %s", archive_drill_sessions(
                    sm, idle_s=3600, archive_dir=Path("/shared/sessions_archive/machine"),
                    prefixes=tuple(p for p in MACHINE_PREFIXES if p not in DRILL_PREFIXES)))
        except Exception:
            logger.warning("drill archive sweep failed", exc_info=True)
        if self.model_pool is None:
            logger.info("drill_review skipped: no model pool")
            return
        logger.info("drill_review: %s", drill_review.run(
            chat_generator(self.model_pool, roles=("core", "prime"), max_tokens=300, temperature=0.3)))

    def _run_samvega_review(self, **kwargs) -> None:
        """aidw.7: review and verify her open Samvega findings."""
        from gaia_core.cognition import samvega_review
        from gaia_core.cognition.self_review import chat_generator, model_generator
        if self.model_pool is None:
            logger.info("samvega_review skipped: no model pool")
            return
        result = samvega_review.run(model_generator(self.model_pool, max_tokens=300, temperature=0.2),
                                    check_interrupted=self.check_interrupted,
                                    # aidw.11: verification by the blind check
                                    confirm_generate=chat_generator(self.model_pool, roles=("core", "prime"),
                                                                    max_tokens=300, temperature=0.0))
        logger.info("samvega_review: %s", result)

    def _run_pattern_mining(self, **kwargs) -> None:
        """gjuh.3: outcome ledger -> patterns.json beside it."""
        from gaia_core.cognition import pattern_miner
        logger.info("pattern_mining: %s", pattern_miner.run())

    def _run_system_digest(self, **kwargs) -> None:
        """gjuh.9: logs + lifecycle + doctor + ledger -> /shared/system/digest.json."""
        from gaia_core.cognition import system_digest
        logger.info("system_digest: %s", system_digest.run())

    def _run_issue_investigation(self, **kwargs) -> None:
        """a0aw.9: look into one open issue and note where the bug is."""
        from pathlib import Path
        from gaia_core.cognition import issue_investigation
        from gaia_core.cognition.self_review import chat_generator
        if self.model_pool is None:
            logger.info("issue_investigation skipped: no model pool")
            return
        done = issue_investigation.run(
            chat_generator(self.model_pool, max_tokens=400, temperature=0.2),
            skills_dir=Path(os.environ.get("GAIA_SKILLS_DIR", "/knowledge/skills")),
            check_interrupted=self.check_interrupted,
        )
        logger.info("issue_investigation: %s", done or "no open issue without a place")

    def _run_codemind_cycle(self, **kwargs) -> None:
        """Run a CodeMind autonomous improvement cycle during sleep.

        Reads pending detections from the detect queue, analyzes them,
        proposes fixes, validates, and optionally applies to candidates/.
        Gated on CODEMIND.enabled in config.
        """
        self._codemind_unproven: Dict[str, str] = {}   # file on disk with a patch not yet proven -> original
        self._codemind_new_test: Optional[Path] = None  # its regression test
        try:
            codemind_cfg = self.config.constants.get("CODEMIND", {})
            if not codemind_cfg.get("enabled", False):
                logger.debug("CodeMind cycle: disabled in config")
                return

            if not codemind_cfg.get("triggers", {}).get("sleep_cycle", True):
                logger.debug("CodeMind cycle: sleep_cycle trigger disabled")
                return

            from gaia_common.utils.codemind_engine import (
                CodeMindEngine,
                CodeMindState,
                TriggerSource,
            )
            from gaia_common.utils.codemind_detector import consume_detections, emit_detection

            # nfi3: candidate files successfully fixed this cycle — becomes
            # a restart manifest at cycle end (self-deploy loop closure).
            _cycle_applied_files: list = []
            _cycle_tested: list = []  # a0aw.2: what the candidate tests said
            _cycle_unjudged: dict = {}  # z4k8: file -> changed lines no earlier test ran
            _cycle_regression_tests: list = []  # a0aw.8: written+proven test files to ship with their fix
            _cycle_replay_confirmed: set = set()  # a0aw.3: issue-sourced, non-vital, replay said symptom's gone
            _cycle_replay_notes: list = []  # a0aw.3: evidence strings for the manifest

            # ── Direct seed bridge (fallback if initiative_cycle didn't run) ──
            # Initiative cycle is gated on serenity; this ensures seeds
            # reach the detect queue even when GAIA isn't serene.
            try:
                from gaia_core.cognition.thought_seed import list_unreviewed_seeds
                for path, seed_data in list_unreviewed_seeds():
                    _seed_type = seed_data.get("seed_type", "")
                    if _seed_type in ("knowledge_gap", "confabulation"):
                        emit_detection(
                            source="sleep_cycle",
                            issue_type="capability_gap",
                            file_path="knowledge/awareness/operational/architecture_facts.md",
                            description=seed_data.get("seed", ""),
                            severity="info",
                            metadata={"seed_file": str(path)},
                        )
                    elif _seed_type == "inference_failure":
                        emit_detection(
                            source="sleep_cycle",
                            issue_type="inference_failure",
                            file_path="",
                            description=seed_data.get("seed", ""),
                            severity="warn",
                            metadata={"seed_file": str(path)},
                        )
            except Exception as _seed_exc:
                logger.debug("CodeMind cycle: seed bridge failed: %s", _seed_exc)

            engine = CodeMindEngine(self.config.constants)
            cycle = engine.start_cycle(TriggerSource.SLEEP_CYCLE)

            self.check_interrupted()

            # DETECT: her issues that name where the bug is (a0aw.7), then the queue
            _limit = engine.config["max_changes_per_cycle"]
            try:
                from gaia_common.utils import codemind_issues
                detections = codemind_issues.detections(limit=_limit)
            except Exception:
                logger.warning("CodeMind: her issues could not be read", exc_info=True)
                detections = []
            if detections:
                logger.info("CodeMind: %d of her issues name a place to fix: %s", len(detections),
                            [d["metadata"]["issue_id"] for d in detections])
            _queued: list = []
            if len(detections) < _limit:
                _queued = consume_detections(limit=_limit - len(detections))
                detections += _queued
            self._codemind_unavailable = False
            self._codemind_deferred = []
            self._codemind_current = None
            _backed_up: set = set()
            _issue_skips: Dict[str, str] = {}  # file -> why an issue's fix wasn't tried
            if not detections:
                logger.info("CodeMind cycle: no pending detections")
                engine.end_cycle("no_detections")
                return

            self.check_interrupted()

            logger.info(
                "CodeMind cycle: processing %d detections (dry_run=%s)",
                len(detections), cycle.dry_run,
            )

            from gaia_common.utils.codemind_engine import CodeMindChange, is_vital_organ
            from gaia_common.utils.codemind_validator import validate_full, validate_diff_safety
            from gaia_common.utils.codemind_analyzer import (
                classify_complexity,
                FixComplexity,
                trace_related_files,
                build_analysis_prompt,
                parse_analysis_response,
                save_blueprint,
                has_blueprint_for,
            )

            _woken = False
            try:
                for detection in detections:
                    if engine.circuit_breaker.is_tripped():
                        # taken from the queue, so it must go back there
                        self._codemind_deferred.append(detection)
                        continue
                    if self._codemind_unavailable:
                        # a0aw.11: no mind to propose; the rest wait too
                        self._codemind_deferred.append(detection)
                        continue
                    self._codemind_current = detection
                    self.check_interrupted()
                    # 3qhn: each detection walks DETECT → ANALYZE on its own;
                    # the one before left the engine at IDLE (or mid-way).
                    if not self._codemind_enter_detection(engine):
                        continue

                    file_path = detection.get("file_path", "")
                    issue = detection.get("description", "")

                    # ── Capability gap: hallucinated-tool-call payload (vp52) →
                    # draft a real skill (9ar0); anything else → awareness note ──
                    if detection.get("issue_type") == "capability_gap":
                        _skill_payload = self._parse_capability_gap_payload(issue)
                        if _skill_payload:
                            try:
                                self._draft_capability_skill(engine, detection, _skill_payload, cycle)
                            except Exception as exc:
                                logger.error("CodeMind: capability skill draft failed: %s", exc, exc_info=True)
                                self._mark_seed_reviewed(detection, "skill_draft_failed")
                            continue
                        try:
                            awareness_path = self._knowledge_path(
                                file_path or "knowledge/awareness/operational/architecture_facts.md")
                            current_awareness = ""
                            if os.path.isfile(awareness_path):
                                with open(awareness_path, "r", encoding="utf-8") as f:
                                    current_awareness = f.read()

                            awareness_prompt = engine.build_awareness_prompt(issue, current_awareness)
                            proposed_addition = self._codemind_propose(awareness_prompt)

                            if proposed_addition and not proposed_addition.strip().startswith("ALREADY_DOCUMENTED"):
                                # Validate: must be short markdown, not code
                                lines = proposed_addition.strip().splitlines()
                                if len(lines) <= 5 and all(len(l) < 200 for l in lines):
                                    if not cycle.dry_run:
                                        os.makedirs(os.path.dirname(awareness_path), exist_ok=True)
                                        with open(awareness_path, "a", encoding="utf-8") as f:
                                            f.write("\n" + proposed_addition.strip() + "\n")
                                        logger.info("CodeMind: awareness updated: %s", awareness_path)
                                    else:
                                        logger.info("CodeMind [dry_run]: would append to %s: %s", awareness_path, proposed_addition.strip()[:100])

                                    engine.record_change(CodeMindChange(
                                        file_path=awareness_path,
                                        issue=issue,
                                        scope_tier=1,
                                        diff_summary=f"awareness addition ({len(lines)} lines)",
                                        applied=not cycle.dry_run,
                                    ))
                                    # Mark seed as reviewed so it doesn't re-queue
                                    self._mark_seed_reviewed(detection, "awareness_updated")
                                else:
                                    logger.warning("CodeMind: awareness proposal too long (%d lines), skipping", len(lines))
                            elif proposed_addition and proposed_addition.strip().startswith("ALREADY_DOCUMENTED"):
                                logger.info("CodeMind: capability gap already documented, skipping")
                                self._mark_seed_reviewed(detection, "already_documented")
                        except Exception as exc:
                            logger.error("CodeMind: awareness update failed: %s", exc, exc_info=True)
                        continue

                    # ── Complexity classification ──
                    # a0aw.7: she named the file (or function) of an issue she
                    # filed: a direct fix there, whatever kind of bug it is. A
                    # behavioral bug otherwise only ever got a blueprint.
                    _from_issue = bool((detection.get("metadata") or {}).get("issue_id"))
                    complexity = FixComplexity.SIMPLE if _from_issue else classify_complexity(detection)

                    if complexity in (FixComplexity.MODERATE, FixComplexity.COMPLEX):
                        if has_blueprint_for(detection):
                            logger.info("CodeMind: a fix blueprint already exists for %s in %s; skipping",
                                        detection.get("issue_type"), detection.get("file_path"))
                            continue
                        # Multi-file or architectural issue — generate blueprint
                        logger.info(
                            "CodeMind: %s issue detected, generating fix blueprint: %s",
                            complexity, issue[:100],
                        )
                        related = trace_related_files(detection)
                        analysis_prompt = build_analysis_prompt(detection, related)
                        analysis_response = self._codemind_propose(analysis_prompt)
                        if analysis_response:
                            blueprint = parse_analysis_response(analysis_response)
                            if blueprint:
                                blueprint.source_detection = detection
                                blueprint.symptom = issue
                                save_blueprint(blueprint)
                                logger.info(
                                    "CodeMind: fix blueprint saved: %s (%d targets)",
                                    blueprint.title, len(blueprint.targets),
                                )
                        engine.record_change(CodeMindChange(
                            file_path=file_path or "(multi-file)",
                            issue=issue,
                            scope_tier=3 if complexity == FixComplexity.COMPLEX else 2,
                            diff_summary=f"blueprint generated ({complexity})",
                        ))
                        continue

                    # ── Simple/trivial: direct fix path ──
                    if not file_path or not engine.is_scope_allowed(file_path):
                        logger.info("CodeMind: scope not allowed for %s", file_path)
                        continue

                    # Check file exists
                    if not os.path.isfile(file_path):
                        logger.info("CodeMind: skipping deleted file: %s", file_path)
                        continue

                    logger.info(
                        "CodeMind detection: [%s] %s — %s",
                        detection.get("issue_type", "unknown"),
                        file_path,
                        issue[:100],
                    )

                    # ── PROPOSE: generate fix via code-architect adapter ──
                    engine.transition(CodeMindState.PROPOSE)
                    self.check_interrupted()

                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            original_content = f.read()
                    except Exception as e:
                        logger.warning("CodeMind: cannot read %s: %s", file_path, e)
                        engine.transition(CodeMindState.IDLE)
                        continue

                    # A file too large to show whole is shown as the function she
                    # named; the patch still applies to the whole file (a0aw.7).
                    prompt_content = original_content
                    if len(original_content) > 30000:
                        from gaia_common.utils.codemind_issues import excerpt
                        prompt_content = excerpt(original_content,
                                                 (detection.get("metadata") or {}).get("symbol", "")) or ""
                        if not prompt_content:
                            logger.info("CodeMind: file too large, skipping: %s", file_path)
                            _issue_skips[file_path] = ("the file is too large to read whole; "
                                                       "name the function where the bug is")
                            engine.transition(CodeMindState.IDLE)
                            continue
                        logger.info("CodeMind: %s is large; showing %s (%d chars)", file_path,
                                    detection["metadata"]["symbol"], len(prompt_content))

                    # a0aw.2: PROPOSE → VALIDATE → APPLY → VERIFY (the touched
                    # module's tests in the candidate). Failed tests restore the
                    # file and go back to PROPOSE once, with what failed.
                    run_tests = bool(engine.config.get("validation", {}).get("pytest", True))
                    attempts = 1 + (int(codemind_cfg.get("test_retries", 1)) if run_tests else 0)
                    feedback = ""
                    extra_test_path: Optional[Path] = None
                    # a0aw.14: the setup self-repair practice settled on
                    rounds = self._codemind_rounds(engine, codemind_cfg, detection, file_path, issue,
                                                   original_content, prompt_content)
                    if rounds is not None:
                        attempts = max(1, int(codemind_cfg["rounds"].get("max", 3)))
                        # Her regression test comes first: practice gave her a
                        # failing test to work from, and a test written before
                        # the fix can't be shaped by it.
                        if run_tests and not cycle.dry_run and bool(codemind_cfg.get("write_regression_test", True)):
                            extra_test_path = self._codemind_write_regression_test(
                                engine, file_path, issue, prompt_content, "",
                                hint=(detection.get("metadata") or {}).get("issue_id")
                                     or os.path.basename(file_path))
                            self._codemind_new_test = extra_test_path
                            if self._codemind_unavailable:
                                engine.transition(CodeMindState.IDLE)
                                continue
                            if extra_test_path:
                                rounds.has_test(extra_test_path.read_text(encoding="utf-8"),
                                                self._codemind_test_report)
                    for attempt in range(attempts):
                        if engine.state != CodeMindState.PROPOSE:
                            engine.transition(CodeMindState.PROPOSE)
                        self.check_interrupted()
                        if rounds is not None:
                            proposed_content = rounds.propose(
                                lambda prompt, temp: self._codemind_think(prompt, temp, codemind_cfg["rounds"],
                                                                          rounds.close_line))
                            if proposed_content is None and rounds.outcome == "patch didn't apply":
                                logger.info("CodeMind: try %d of %d for %s didn't apply (%s)",
                                            attempt + 1, attempts, file_path, rounds.why)
                                _issue_skips[file_path] = f"no usable patch in {attempt + 1} tries: {rounds.why}"
                                self._codemind_keep_attempt(
                                    cycle.cycle_id, (detection.get("metadata") or {}).get("issue_id")
                                    or os.path.basename(file_path), attempt, file_path, original_content,
                                    original_content, {"summary": f"didn't apply: {rounds.why}",
                                                       "output": rounds.answer}, None)
                                if attempt + 1 < attempts:
                                    continue
                        else:
                            proposed_content = self._codemind_propose_fix(
                                engine, file_path, issue + feedback, original_content, codemind_cfg,
                                prompt_content=prompt_content)
                        if proposed_content is None:
                            engine.transition(CodeMindState.IDLE)
                            break

                        # ── VALIDATE: syntax + lint + diff safety ──
                        engine.transition(CodeMindState.VALIDATE)
                        self.check_interrupted()

                        val_result = validate_full(
                            proposed_content, file_path,
                            checks=engine.config.get("validation", {}),
                        )
                        safety = validate_diff_safety(original_content, proposed_content)

                        change = CodeMindChange(
                            file_path=file_path,
                            issue=issue,
                            scope_tier=engine.config["scope_tiers"].get("tier2_supervised", 2),
                            diff_summary=f"safety={safety.get('safe')}, ratio={safety.get('change_ratio', 'N/A')}",
                            validation_result=val_result.to_dict(),
                        )

                        _hint = (detection.get("metadata") or {}).get("issue_id") or os.path.basename(file_path)
                        if not val_result.passed or not safety.get("safe", True):
                            # kept too: rejected before it was applied (24bs: an 80% rewrite)
                            self._codemind_keep_attempt(
                                cycle.cycle_id, _hint, attempt, file_path, original_content, proposed_content,
                                {"summary": f"not applied: {val_result.errors if not val_result.passed else safety.get('reason')}"},
                                None)
                        if not val_result.passed:
                            change.error = f"Validation failed: {val_result.errors}"
                            logger.warning("CodeMind: validation failed for %s: %s", file_path, val_result.errors)
                            engine.record_change(change)
                            if rounds is not None and attempt + 1 < attempts:
                                rounds.failed("rejected", change.error)
                                continue
                            engine.transition(CodeMindState.IDLE)
                            break

                        if not safety.get("safe", True):
                            change.error = f"Diff safety failed: {safety.get('reason')}"
                            logger.warning("CodeMind: diff too destructive for %s: %s", file_path, safety.get("reason"))
                            engine.record_change(change)
                            if rounds is not None and attempt + 1 < attempts:
                                rounds.failed("rejected", change.error)
                                continue
                            engine.transition(CodeMindState.IDLE)
                            break

                        # ── APPLY (if not dry_run) ──
                        if cycle.dry_run:
                            logger.info("CodeMind [dry_run]: would apply fix to %s", file_path)
                            change.applied = False
                            engine.record_change(change)
                            engine.transition(CodeMindState.IDLE)
                            break

                        # ── a0aw.8: write a regression test while the original is
                        # still on disk — it's only trustworthy proof if it fails
                        # against the unfixed code. For a seed or queue detection it is
                        # advisory; for her issue's fix it is the proof the bug is gone
                        # (with a replay the other way to show it, n0by). Tried again on
                        # a later attempt if the first gave none.
                        if (extra_test_path is None
                                and bool(codemind_cfg.get("write_regression_test", True))):
                            extra_test_path = self._codemind_write_regression_test(
                                engine, file_path, issue + feedback, prompt_content,
                                change.diff_summary,
                                hint=(detection.get("metadata") or {}).get("issue_id")
                                     or os.path.basename(file_path))
                            self._codemind_new_test = extra_test_path
                            if rounds is not None and extra_test_path:
                                rounds.has_test(extra_test_path.read_text(encoding="utf-8"),
                                                self._codemind_test_report)

                        engine.transition(CodeMindState.APPLY)
                        self.check_interrupted()

                        try:
                            import shutil
                            backup_path = f"{file_path}.bak"
                            if file_path not in _backed_up:
                                shutil.copy2(file_path, backup_path)
                                _backed_up.add(file_path)
                            self._codemind_unproven[file_path] = original_content
                            with open(file_path, "w", encoding="utf-8") as f:
                                f.write(proposed_content)
                            logger.info("CodeMind: applied fix to %s (backup at %s)", file_path, backup_path)
                        except Exception as e:
                            change.error = f"Apply failed: {e}"
                            logger.warning("CodeMind: apply failed for %s: %s", file_path, e)
                            engine.record_change(change)
                            engine.transition(CodeMindState.IDLE)
                            break

                        # ── VERIFY: the module's tests, in the candidate ──
                        if run_tests:
                            engine.transition(CodeMindState.VERIFY)
                            from gaia_common.utils.codemind_tests import run_test_step
                            tested = run_test_step(
                                file_path, extra=[str(extra_test_path)] if extra_test_path else None,
                                trace=True)
                            change.validation_result = {**(change.validation_result or {}), "tests": {
                                k: tested.get(k) for k in ("ok", "service", "paths", "summary")}}
                            _kept = self._codemind_keep_attempt(
                                cycle.cycle_id, (detection.get("metadata") or {}).get("issue_id")
                                or os.path.basename(file_path), attempt, file_path, original_content,
                                proposed_content, tested, extra_test_path)
                            if _kept:
                                change.validation_result["attempt_dir"] = _kept
                            if not tested.get("ok"):
                                with open(file_path, "w", encoding="utf-8") as f:
                                    f.write(original_content)
                                change.error = f"Tests failed: {tested.get('summary')}"
                                logger.warning("CodeMind: tests failed for %s (%s); file restored%s",
                                               file_path, tested.get("summary"),
                                               ", proposing again" if attempt + 1 < attempts else "")
                                engine.record_change(change)
                                feedback = (
                                    "\n\nYour previous fix for this failed the module's tests in the candidate "
                                    f"({tested.get('summary')}). Their report:\n"
                                    f"{str(tested.get('output', ''))[-2000:]}\n"
                                    "Propose a fix that keeps these tests passing, or answer CANNOT_FIX.")
                                if rounds is not None:
                                    rounds.failed("tests still fail", str(tested.get("summary")),
                                                  str(tested.get("output", "")))
                                    from gaia_common.utils.codemind_rounds import only_failure_in
                                    if extra_test_path and only_failure_in(
                                            str(tested.get("output", "")), str(extra_test_path)):
                                        rounds.recheck_test = partial(
                                            self._codemind_recheck_test, engine, file_path, issue,
                                            prompt_content, extra_test_path, rounds,
                                            str(tested.get("output", "")), codemind_cfg["rounds"])
                                if attempt + 1 >= attempts:
                                    engine.transition(CodeMindState.IDLE)
                                continue
                            logger.info("CodeMind: tests passed for %s: %s", file_path, tested.get("summary"))
                            # z4k8: her own test shows only what she believes;
                            # the tests that were there before judge the change
                            # only if they run the lines she changed.
                            _unjudged = self._codemind_unjudged(original_content, proposed_content,
                                                                tested.get("lines_run"))
                            change.validation_result["unjudged_lines"] = _unjudged
                            if _unjudged:
                                _cycle_unjudged[file_path] = _unjudged
                                logger.info("CodeMind: no earlier test runs lines %s of %s; it waits for review",
                                            _unjudged, os.path.basename(file_path))
                            else:
                                _cycle_unjudged.pop(file_path, None)
                            _cycle_tested.append(
                                f"{os.path.basename(file_path)}: {tested.get('summary')}"
                                + (" (its regression test was corrected after the fix was written: check the test too)"
                                   if rounds is not None and rounds.test_rewritten else ""))

                        # ── a0aw.3: replay the offending turn on the candidate —
                        # the module's tests prove the function behaves; this
                        # proves the real symptom is gone, independent of whether
                        # her diagnosis even named the right place.
                        _replay_result: Optional[dict] = None
                        if _from_issue and bool(codemind_cfg.get("replay_check", True)):
                            from gaia_common.utils import codemind_replay
                            _meta = detection.get("metadata") or {}
                            _checks = (codemind_replay.check_for_playbook(_meta.get("playbook", ""))
                                       if _meta.get("original_prompt") else None)
                            if _checks:
                                if not run_tests:
                                    engine.transition(CodeMindState.VERIFY)
                                self.check_interrupted()
                                _replay_result = codemind_replay.replay_turn(_meta["original_prompt"], **_checks)
                                if _replay_result.get("symptom_seen"):
                                    with open(file_path, "w", encoding="utf-8") as f:
                                        f.write(original_content)
                                    change.error = f"Replay: symptom still present ({_replay_result.get('detail')})"
                                    change.validation_result = {**(change.validation_result or {}),
                                                                "replay": _replay_result}
                                    logger.warning(
                                        "CodeMind: replay still shows the symptom for %s (%s); file restored%s",
                                        file_path, _replay_result.get("detail"),
                                        ", proposing again" if attempt + 1 < attempts else "")
                                    engine.record_change(change)
                                    feedback = (
                                        "\n\nYour previous fix passed the tests, but replaying the original "
                                        "request against the candidate still showed the symptom "
                                        f"({_replay_result.get('detail')}). Propose a different fix, or "
                                        "answer CANNOT_FIX.")
                                    if rounds is not None:
                                        rounds.failed("rejected", change.error)
                                    if attempt + 1 >= attempts:
                                        engine.transition(CodeMindState.IDLE)
                                    continue
                                if _replay_result.get("ok"):
                                    change.validation_result = {**(change.validation_result or {}),
                                                                "replay": _replay_result}
                                else:
                                    _replay_result = None  # inconclusive — trusted neither way

                        # n0by: an issue's fix is kept only with proof the bug is
                        # gone. The module's own tests only say nothing broke: her
                        # 24bs patch (strip "____" from the reply) passed 85 of
                        # them while touching nothing in the issue, its regression
                        # test lost to a markdown fence and no replay to run, and
                        # was proposed for promotion.
                        _replayed = bool(_replay_result and _replay_result.get("ok")
                                         and not _replay_result.get("symptom_seen"))
                        if _from_issue and not ((extra_test_path and run_tests) or _replayed):
                            with open(file_path, "w", encoding="utf-8") as f:
                                f.write(original_content)
                            change.error = ("Not kept: nothing showed the bug is gone (no regression test that "
                                            "failed before the fix, and no replay of the turn)")
                            logger.warning("CodeMind: no proof the bug is gone for %s; file restored%s", file_path,
                                           ", proposing again" if attempt + 1 < attempts else "")
                            engine.record_change(change)
                            feedback = (
                                "\n\nYour previous fix passed the module's tests, but nothing showed the bug is "
                                "gone: no regression test reproduced it. Fix the cause the issue describes, so a "
                                "test built from the issue's quoted case fails before and passes after, or answer "
                                "CANNOT_FIX.")
                            if rounds is not None:
                                rounds.failed("rejected", change.error)
                            if attempt + 1 >= attempts:
                                engine.transition(CodeMindState.IDLE)
                            continue

                        change.applied = True
                        self._codemind_unproven.pop(file_path, None)
                        self._codemind_new_test = None
                        _cycle_applied_files.append(file_path)
                        if extra_test_path:
                            _cycle_regression_tests.append(str(extra_test_path))
                        if _replay_result and _replay_result.get("ok") and not _replay_result.get("symptom_seen"):
                            _cycle_replay_confirmed.add(file_path)
                            _cycle_replay_notes.append(
                                f"{os.path.basename(file_path)}: replay confirmed symptom gone "
                                f"({_replay_result.get('detail')})")
                        engine.record_change(change)
                        engine.transition(CodeMindState.IDLE)
                        break

                    # a0aw.8: a test written for a fix that was never kept is an
                    # orphan — never leave a permanently-failing test in the tree.
                    if extra_test_path and file_path not in _cycle_applied_files:
                        extra_test_path.unlink(missing_ok=True)
                        self._codemind_new_test = None
            except TaskInterruptedError:
                # Woken mid-fix (a0aw.14): nothing unproven stays on disk, what
                # wasn't finished waits, and what was kept before is reported.
                _woken = True
                self._codemind_undo_unproven()
                _at = next((n for n, d in enumerate(detections) if d is self._codemind_current), 0)
                self._codemind_deferred += [d for d in detections[_at:]
                                            if all(d is not x for x in self._codemind_deferred)]
                cycle.errors.append("woken before it finished")

            # a0aw.7: tell her issues how it went
            _changes = list(engine._current_cycle.changes) if engine._current_cycle else []
            _deferred = list(self._codemind_deferred)
            for detection in detections:
                if not (detection.get("metadata") or {}).get("issue_id") or cycle.dry_run:
                    continue
                if any(detection is d for d in _deferred):
                    continue   # not tried: no mind was loaded (a0aw.11)
                fp = detection.get("file_path", "")
                mine = [c for c in _changes if c.get("file_path") == fp]
                kept = fp in _cycle_applied_files
                tests = ((mine[-1].get("validation_result") or {}).get("tests") or {}) if mine else {}
                replay = ((mine[-1].get("validation_result") or {}).get("replay") or {}) if mine else {}
                if kept:
                    why = f"candidate tests: {tests.get('summary') or 'not run'}"
                    if replay:
                        why += f"; replay confirmed symptom gone on gaia-core-candidate ({replay.get('detail', '')})"
                    _user_reported = bool((detection.get("metadata") or {}).get("reported_by_user"))
                    if is_vital_organ(fp) or fp not in _cycle_replay_confirmed or _user_reported:
                        why += "; waiting for Azrael to review and promote" + (
                            f" ({os.path.basename(fp)} is a vital organ)" if is_vital_organ(fp) else "")
                    else:
                        why += "; self-deploying (not a vital organ, replay confirmed the symptom is gone)"
                elif mine:
                    why = mine[-1].get("error") or "no change was kept"
                else:
                    why = _issue_skips.get(fp, "no fix was proposed (the model declined or gave no answer)")
                try:
                    codemind_issues.record_attempt(detection, kept, why)
                except Exception:
                    logger.warning("CodeMind: could not record the attempt on %s",
                                   detection["metadata"]["issue_id"], exc_info=True)

            _outcome = "complete"
            if _deferred:
                from gaia_common.utils.codemind_detector import requeue_detections
                back = [d for d in _deferred if any(d is q for q in _queued)]
                kept = requeue_detections(back) if back else 0
                why = ("no mind loaded to propose" if self._codemind_unavailable
                       else "woken" if _woken else "the cycle's change limit was reached")
                cycle.errors.append(f"{why}: {len(_deferred)} detection(s) not tried, "
                                    f"{kept} put back in the queue")
                _outcome = "deferred"
            result = engine.end_cycle(_outcome)
            logger.info("CodeMind cycle complete: %s", result)

            # ── nfi3: close the loop — validated candidate fixes become a
            # restart manifest (promote + deadman-supervised deploy). The
            # doctor still gates everything (kill switch, gear, rollback).
            # A vital organ (main.py, agent_core.py, ...) is never self-deployed:
            # its manifest goes to the architect queue for Azrael (a0aw.7; the
            # gate existed as is_vital_organ but nothing called it).
            # a0aw.3: a fix for one of her issues on a NON-vital file now
            # self-deploys once replay confirms the symptom is gone — a vital
            # organ (_vital, via `or`) always goes to Azrael regardless.
            _from_issues = {d.get("file_path") for d in detections if (d.get("metadata") or {}).get("issue_id")}
            # An issue a person reported (source "user...") never self-deploys:
            # its fix waits for Azrael even when the replay confirms it.
            _from_user = {d.get("file_path") for d in detections
                          if (d.get("metadata") or {}).get("reported_by_user")}
            _vital = [f for f in _cycle_applied_files if is_vital_organ(f)]
            _review = _vital or [f for f in _cycle_applied_files
                                  if (f in _from_issues and f not in _cycle_replay_confirmed)
                                  or f in _from_user or f in _cycle_unjudged]
            if _cycle_applied_files and bool(codemind_cfg.get("self_deploy", True)):
                try:
                    from gaia_common.utils.codemind_manifest import build_manifest_for_files
                    _repo = os.environ.get("GAIA_REPO_ROOT", "/gaia/GAIA_Project")
                    manifest, merr = build_manifest_for_files(
                        [os.path.relpath(f, _repo) if os.path.isabs(f) else f
                         for f in _cycle_applied_files + _cycle_regression_tests],
                        requested_by="codemind",
                        evidence=[f"validate_full + diff_safety passed on {len(_cycle_applied_files)} file(s)"]
                        + [f"candidate tests: {t}" for t in _cycle_tested]
                        + [f"replay: {t}" for t in _cycle_replay_notes]
                        + [f"no test that existed before the change runs {os.path.basename(f)} lines {why}"
                           for f, why in _cycle_unjudged.items() if f in _cycle_applied_files],
                    )
                    if merr:
                        logger.info("CodeMind: no self-deploy manifest (%s)", merr)
                    else:
                        from gaia_common.utils.codemind_manifest import restart_requests_dir
                        req_dir = (os.path.join(os.environ.get("SHARED_DIR", "/shared"),
                                                "doctor", "architect_queue")
                                   if _review else restart_requests_dir())
                        if _review:
                            manifest["status"] = "awaiting_architect"
                            manifest["vital_organs"] = [os.path.basename(f) for f in _vital]
                            manifest["from_issues"] = sorted(f for f in _cycle_applied_files if f in _from_issues)
                            manifest["unjudged"] = {os.path.basename(f): why for f, why in _cycle_unjudged.items()
                                                    if f in _cycle_applied_files}
                        os.makedirs(req_dir, exist_ok=True)
                        mpath = os.path.join(req_dir, f"{manifest['id']}.json")
                        with open(mpath, "w", encoding="utf-8") as f:
                            _json.dump(manifest, f, indent=2)
                        logger.info(
                            "CodeMind: %s manifest written: %s (services=%s, %d file(s))",
                            "architect-queue" if _review else "self-deploy",
                            manifest["id"], manifest["services"], len(_cycle_applied_files))
                except Exception:
                    logger.warning("CodeMind: manifest write failed (fixes remain in candidates)",
                                   exc_info=True)
            if _woken:
                raise TaskInterruptedError("CodeMind cycle woken; unfinished fixes put back")

        except TaskInterruptedError:
            self._codemind_undo_unproven()
            raise
        except Exception as e:
            self._codemind_undo_unproven()
            logger.warning("CodeMind cycle failed: %s", e, exc_info=True)

    # ------------------------------------------------------------------
    def _codemind_propose_fix(self, engine, file_path: str, issue: str, original_content: str,
                              codemind_cfg: dict, prompt_content: Optional[str] = None) -> Optional[str]:
        """The proposed new content of file_path, or None (declined or nothing).
        s4r2 patch-mode first: surgical SEARCH/REPLACE, so output shrinks from
        O(file) to O(change) and untouched code can't be mangled; any parse or
        apply failure falls back to the whole-file prompt. `prompt_content` is
        what the model is shown when that isn't the whole file (an excerpt of
        a large one, a0aw.7); then there is no whole-file fallback."""
        shown = original_content if prompt_content is None else prompt_content
        partial = shown != original_content
        documents = self._codemind_documents(codemind_cfg, file_path, issue)
        if bool(codemind_cfg.get("patch_mode", True)) or partial:
            from gaia_common.utils.codemind_patch import parse_patch_blocks, apply_patch
            patch_response = self._codemind_propose(engine.build_fix_prompt(
                file_path=file_path,
                issue_description=issue,
                file_content=shown,
                patch_mode=True,
                documents=documents,
            ))
            if patch_response and patch_response.strip().startswith("CANNOT_FIX"):
                logger.info("CodeMind: LLM declined (patch mode): %s", patch_response.strip()[:200])
                return None
            if patch_response:
                blocks, perr = parse_patch_blocks(patch_response)
                if perr:
                    logger.info("CodeMind: patch parse failed (%s) — falling back to whole-file", perr)
                else:
                    patched, aerr = apply_patch(original_content, blocks)
                    if aerr:
                        logger.info("CodeMind: patch apply failed (%s) — falling back to whole-file", aerr)
                    else:
                        logger.info("CodeMind: patch-mode fix applied (%d block(s))", len(blocks))
                        return patched

        if partial:
            logger.info("CodeMind: no usable patch for an excerpt of %s; no whole-file fallback", file_path)
            return None
        proposed = self._codemind_propose(engine.build_fix_prompt(
            file_path=file_path,
            issue_description=issue,
            file_content=original_content,
            documents=documents,
        ))
        if not proposed:
            return None
        if proposed.strip().startswith("CANNOT_FIX"):
            logger.info("CodeMind: LLM declined: %s", proposed.strip()[:200])
            return None
        return proposed

    # ------------------------------------------------------------------
    @staticmethod
    def _codemind_unjudged(original: str, proposed: str, lines_run) -> str:
        """z4k8: the changed lines no test that existed before the change ran,
        as spans ("12-14, 30"); "" when they all ran. When the runner reported
        no lines, the change counts as unjudged."""
        from gaia_common.utils import codemind_trace as ct
        changed = ct.changed_lines(original, proposed)
        if not changed:
            return ""
        if lines_run is None:
            return "all (the test run reported no line trace)"
        return ct.spans(ct.unjudged(proposed, changed, set(lines_run)))

    # ------------------------------------------------------------------
    def _codemind_write_regression_test(
        self, engine, file_path: str, issue: str, prompt_content: str,
        diff_summary: str, hint: str,
    ) -> Optional[Path]:
        """a0aw.8: ask for a pytest module reproducing this bug; keep it only
        if it fails on the untouched original (file_path still holds it here
        when this is called) — that's the proof it exercises the bug, not
        theater. Soft/advisory throughout: a decline, an unparsable response,
        or a test that doesn't reproduce the bug all return None and change
        nothing — VERIFY then runs exactly what it runs today."""
        from gaia_common.utils import codemind_regression, codemind_tests
        from gaia_common.utils.codemind_rounds import TEST_CLOSE_LINE

        repo_root = Path(os.environ.get("GAIA_REPO_ROOT", str(codemind_tests.REPO_ROOT)))
        located = codemind_tests.locate(file_path, repo_root=repo_root)
        if located is None:
            return None
        service, root, module = located

        prompt = engine.build_regression_test_prompt(
            file_path=file_path, module=module, issue_description=issue,
            file_content=prompt_content, patch_summary=diff_summary,
            uses=self._codemind_uses(file_path, repo_root))
        # r5z1: a wrong test blocks every right fix, so she thinks about it too
        rc = self.config.constants.get("CODEMIND", {}).get("rounds")
        response = (self._codemind_think(prompt, 0.6, rc, TEST_CLOSE_LINE) if rc
                    else self._codemind_propose(prompt))
        if not response or response.strip().startswith("NO_TEST"):
            return None
        response = codemind_regression.extract_test_code(response)   # bqzt: a fence lost the test

        ok, why = codemind_regression.validate_test_code(response, module)
        if not ok:
            logger.info("CodeMind: regression test for %s rejected (%s)", file_path, why)
            return None

        path = codemind_regression.write_test(root, response, codemind_regression.test_filename(hint))
        rel = str(path.relative_to(root))
        self._codemind_new_test = path   # removed if she is woken from here on
        result = codemind_tests.run_tests(service, [rel])
        self._codemind_test_report = str(result.get("output", ""))
        if result.get("ok"):
            logger.info("CodeMind: regression test for %s passed against the UNFIXED original "
                       "(proves nothing); discarding: %s", file_path, rel)
            path.unlink(missing_ok=True)
            return None
        reproduced, why = codemind_regression.reproduces(str(result.get("summary", "")))
        if not reproduced:
            logger.info("CodeMind: regression test for %s doesn't reproduce the bug (%s); "
                       "discarding: %s", file_path, why, rel)
            path.unlink(missing_ok=True)
            return None
        logger.info("CodeMind: regression test for %s fails on the original as expected (%s): %s",
                   file_path, result.get("summary"), rel)
        return path

    # ------------------------------------------------------------------
    @staticmethod
    def _mark_seed_reviewed(detection: dict, decision: str) -> None:
        """Mark the originating thought seed as reviewed so it doesn't re-queue."""
        seed_file = detection.get("metadata", {}).get("seed_file")
        if not seed_file:
            return
        try:
            from gaia_core.cognition.thought_seed import get_seed_by_id, update_seed
            fname = os.path.basename(seed_file)
            seed_data = get_seed_by_id(fname)
            if seed_data:
                seed_data["reviewed"] = True
                seed_data["review_decision"] = decision
                update_seed(fname, seed_data)
        except Exception as exc:
            logger.debug("CodeMind: failed to mark seed reviewed: %s", exc)

    # ------------------------------------------------------------------
    # Capability-gap → real skill draft (9ar0)
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_capability_gap_payload(seed_text: str) -> Optional[dict]:
        """Extract vp52's structured payload from a capability_gap seed's text.

        vp52 (gaia_core/main.py) embeds attempted_tool_name/action/params/
        user_request as one JSON blob appended after "Payload: " in the
        seed text it plants. Returns None (falls through to the generic
        awareness-note path) for anything not shaped this way — older/other
        capability_gap seeds, or a parse failure, must never change existing
        behavior.
        """
        if not seed_text or "Payload: " not in seed_text:
            return None
        try:
            raw = seed_text.split("Payload: ", 1)[1].strip()
            payload = _json.loads(raw)
            if isinstance(payload, dict) and payload.get("attempted_tool_name"):
                return payload
        except Exception:
            pass
        return None

    def _draft_capability_skill(
        self, engine, detection: dict, payload: dict, cycle,
    ) -> None:
        """9ar0: draft a real, sandbox-tested PLAYBOOK skill for a
        hallucinated tool call, instead of only documenting the gap.

        Lands the draft INERT under knowledge/skills/auto/ — status: draft,
        enabled: false in frontmatter, enforced at the routing layer by
        SkillGateway (not just documentation) — and never writes into
        gaia-mcp's live skills directory. Promotion is a separate, manual
        step (scripts/promote_capability_skill.sh).
        """
        from gaia_common.utils.codemind_engine import CodeMindChange
        from gaia_common.utils.codemind_validator import validate_syntax
        from gaia_common.utils.skill_code_safety import lint_skill_source
        from gaia_common.utils.skill_sandbox import run_sandboxed
        from gaia_common.utils.skill_creator import slugify_pattern

        attempted_tool_name = str(payload.get("attempted_tool_name", "")).strip()
        attempted_tool_action = str(payload.get("attempted_tool_action") or "").strip()
        attempted_tool_params = payload.get("attempted_tool_params") or {}
        user_request = str(payload.get("user_request", "")).strip()

        slug = "capgap_" + slugify_pattern(f"{attempted_tool_name}_{attempted_tool_action or 'default'}")
        # Absolute, config-driven path (matches main.py:2244's
        # architecture_facts.md convention and every other KNOWLEDGE_DIR
        # consumer in this codebase) — NOT a relative "knowledge/..." path.
        # Verified live in gaia-core-candidate: cwd is /app, where a
        # relative "knowledge/" resolves to a stray, near-empty local dir
        # (only a "seeds" subdir) — the real knowledge tree is bind-mounted
        # at the absolute path self.config.KNOWLEDGE_DIR (/knowledge). The
        # adjacent capability_gap awareness-note branch above still uses a
        # relative path and appears to share this bug (filed separately).
        skill_dir = Path(self.config.KNOWLEDGE_DIR) / "skills" / "auto" / slug
        skill_md_path = skill_dir / "SKILL.md"
        source_path = skill_dir / "skill_source.py"

        if skill_md_path.exists():
            logger.info("CodeMind: capability skill draft already exists for '%s', skipping", slug)
            self._mark_seed_reviewed(detection, "already_drafted")
            return

        prompt = engine.build_capability_skill_prompt(
            attempted_tool_name, attempted_tool_action, attempted_tool_params, user_request,
        )
        code = self._codemind_propose(prompt)

        if not code or code.strip().startswith("CANNOT_DRAFT"):
            logger.info(
                "CodeMind: declined to draft a capability skill for '%s': %s",
                attempted_tool_name, (code or "no response")[:200],
            )
            self._mark_seed_reviewed(detection, "draft_declined")
            return

        # Bounded retry: syntax, then safety lint — one reroll each,
        # feedback-driven. Never write a broken or unsafe draft to disk.
        syntax_result = validate_syntax(code)
        if not syntax_result.passed:
            retry_prompt = prompt + (
                f"\n\nYour previous attempt failed to parse: {'; '.join(syntax_result.errors)}. "
                "Respond again with ONLY a corrected, complete module."
            )
            code = self._codemind_propose(retry_prompt) or ""
            syntax_result = validate_syntax(code)
            if not syntax_result.passed:
                logger.warning(
                    "CodeMind: capability skill draft for '%s' failed syntax twice, abandoning: %s",
                    attempted_tool_name, syntax_result.errors,
                )
                self._mark_seed_reviewed(detection, "skill_draft_failed")
                return

        lint_result = lint_skill_source(code)
        if not lint_result.ok:
            retry_prompt = prompt + (
                f"\n\nYour previous attempt violated safety rules: {'; '.join(lint_result.violations)}. "
                "Respond again with ONLY a corrected, complete module that avoids these."
            )
            code = self._codemind_propose(retry_prompt) or ""
            if not validate_syntax(code).passed:
                logger.warning(
                    "CodeMind: capability skill draft for '%s' broke syntax on lint-retry, abandoning",
                    attempted_tool_name,
                )
                self._mark_seed_reviewed(detection, "skill_draft_failed")
                return
            lint_result = lint_skill_source(code)
            if not lint_result.ok:
                logger.warning(
                    "CodeMind: capability skill draft for '%s' failed safety lint twice, abandoning: %s",
                    attempted_tool_name, lint_result.violations,
                )
                self._mark_seed_reviewed(detection, "skill_draft_failed")
                return

        sandbox_result = run_sandboxed(code, attempted_tool_params)

        if cycle.dry_run:
            logger.info(
                "CodeMind [dry_run]: would draft capability skill '%s' (sandbox_ok=%s)",
                slug, sandbox_result.ok,
            )
            engine.record_change(CodeMindChange(
                file_path=str(skill_md_path),
                issue=user_request,
                scope_tier=2,
                diff_summary=f"[dry_run] would draft PLAYBOOK skill (sandbox_ok={sandbox_result.ok})",
                applied=False,
            ))
            self._mark_seed_reviewed(detection, "skill_drafted_dry_run")
            return

        skill_dir.mkdir(parents=True, exist_ok=True)
        source_path.write_text(code, encoding="utf-8")

        now_iso = datetime.now(timezone.utc).isoformat()
        description = (
            user_request[:200].replace("\n", " ").strip()
            or f"Auto-drafted handler for {attempted_tool_name}"
        )
        sandbox_summary = (sandbox_result.error or "ok")[:200].replace("\n", " ")
        frontmatter = (
            "---\n"
            f"name: {slug}\n"
            f"description: {description}\n"
            "version: 1\n"
            "execution_mode: PLAYBOOK\n"
            "domain: auto\n"
            "status: draft\n"
            "enabled: false\n"
            "codemind_source: capability_gap\n"
            f"attempted_tool_name: {attempted_tool_name}\n"
            f"attempted_tool_action: {attempted_tool_action or 'none'}\n"
            f"source_seed: {detection.get('metadata', {}).get('seed_file', '')}\n"
            f"sandbox_tested: {'true' if sandbox_result.ok else 'false'}\n"
            f"sandbox_summary: {sandbox_summary}\n"
            f"generated_at: {now_iso}\n"
            "---\n\n"
            f"# CodeMind-drafted skill for hallucinated tool `{attempted_tool_name}`\n\n"
            "**Status**: draft — landed inert (status: draft, enabled: false) via the "
            "CodeMind capability_gap loop (9ar0/vp52). Requires manual review and "
            "`scripts/promote_capability_skill.sh` before it is reachable by Core/Prime.\n\n"
            f"**Original user request**: {user_request}\n\n"
            f"**Hallucinated call**: `{attempted_tool_name}({attempted_tool_action}, "
            f"{_json.dumps(attempted_tool_params, default=str)})`\n\n"
            f"**Sandbox result**: ok={sandbox_result.ok} — {sandbox_summary}\n\n"
            "See `skill_source.py` in this directory for the drafted implementation.\n"
        )
        skill_md_path.write_text(frontmatter, encoding="utf-8")

        logger.info(
            "CodeMind: drafted capability skill '%s' (sandbox_ok=%s) -> %s",
            slug, sandbox_result.ok, skill_md_path,
        )

        engine.record_change(CodeMindChange(
            file_path=str(skill_md_path),
            issue=user_request,
            scope_tier=2,
            diff_summary=f"drafted PLAYBOOK skill, draft/disabled, sandbox_ok={sandbox_result.ok}",
            applied=False,
        ))
        self._mark_seed_reviewed(detection, "skill_drafted")

    # CodeMind — LLM proposal via code-architect adapter
    # ------------------------------------------------------------------

    def _inference_timeout(self, gpu_default: int = 90) -> int:
        """Timeout (seconds) for direct-HTTP inference calls, scaled by gear.

        Sleep cognition deliberately rides the CPU GGUF backend when the GPU
        is dark (dream-work must never wake the GPU), and CPU generations run
        minutes, not seconds. Mirror the call sites' own model preference:
        if GPU Prime is resident keep the snappy default, otherwise budget
        for CPU (GAIA_Project-q5ab).
        """
        try:
            if self.model_pool is not None and self.model_pool.models.get("gpu_prime") is not None:
                return gpu_default
        except Exception:
            pass
        try:
            return int(os.getenv("SLEEP_CPU_INFERENCE_TIMEOUT", "480"))
        except ValueError:
            return 480

    @staticmethod
    def _codemind_keep_attempt(cycle_id: str, hint: str, attempt: int, file_path: str,
                               original: str, proposed: str, tested: dict,
                               test_path: Optional[Path]) -> str:
        """Keep what one attempt tried, whatever the tests said: the diff, the
        regression test it wrote and the full test report. The file is
        restored and an orphan test deleted when a fix fails, and the
        changelog kept only a summary ('1 failed, 9 passed'), so a failed
        attempt couldn't be read or learned from (c2kz trial, 2026-11-25).
        Returns the directory, or '' if it couldn't be written."""
        import difflib
        try:
            base = Path(os.environ.get("CODEMIND_ATTEMPTS_DIR", "/shared/codemind/attempts"))
            safe = re.sub(r"[^\w.-]+", "_", f"{hint}_{attempt + 1}")[:80]
            out = base / cycle_id / safe
            out.mkdir(parents=True, exist_ok=True)
            rel = file_path.split("/candidates/", 1)[-1]
            (out / "patch.diff").write_text("".join(difflib.unified_diff(
                original.splitlines(True), proposed.splitlines(True),
                fromfile=f"a/{rel}", tofile=f"b/{rel}")), encoding="utf-8")
            if test_path and Path(test_path).is_file():
                (out / Path(test_path).name).write_text(Path(test_path).read_text(encoding="utf-8"),
                                                        encoding="utf-8")
            (out / "tests.txt").write_text(
                f"{tested.get('summary', '')}\n{tested.get('paths', '')}\n\n{tested.get('output', '')}",
                encoding="utf-8")
            return str(out)
        except Exception:
            logger.debug("CodeMind: attempt not kept", exc_info=True)
            return ""

    @staticmethod
    def _codemind_uses(file_path: str, repo_root: Path) -> str:
        """What file_path imports from the rest of the code, as defined there
        (the original is on disk whenever this is asked)."""
        from gaia_common.utils.codemind_regression import imported_definitions
        try:
            return imported_definitions(Path(file_path).read_text(encoding="utf-8"), repo_root)
        except OSError:
            return ""

    def _codemind_recheck_test(self, engine, file_path: str, issue: str, shown: str, test_path: Path,
                               rounds, report: str, rc: dict) -> bool:
        """She sent the same fix again after it failed only on her own test:
        ask whether the test is wrong (r5z1). True when it was and a corrected
        one that still fails on the original is in its place; the fix is then
        tested again. Anything else leaves the old test as it was."""
        from gaia_common.utils import codemind_regression, codemind_tests
        from gaia_common.utils.codemind_rounds import TEST_CLOSE_LINE, failure_lines
        located = codemind_tests.locate(
            file_path, repo_root=Path(os.environ.get("GAIA_REPO_ROOT", str(codemind_tests.REPO_ROOT))))
        if located is None:
            return False
        service, root, module = located
        old = test_path.read_text(encoding="utf-8")
        answer = self._codemind_think(engine.build_test_recheck_prompt(
            module, issue, shown, rounds.answer, old, failure_lines(report),
            uses=self._codemind_uses(file_path, Path(os.environ.get("GAIA_REPO_ROOT", str(codemind_tests.REPO_ROOT))))),
            0.6, rc, TEST_CLOSE_LINE)
        if not answer or answer.strip().startswith("TEST_OK"):
            logger.info("CodeMind: her regression test for %s stands", file_path)
            return False
        new = codemind_regression.extract_test_code(answer)
        ok, why = codemind_regression.validate_test_code(new, module)
        if ok and new.strip() != old.strip():
            test_path.write_text(new + "\n", encoding="utf-8")
            result = codemind_tests.run_tests(service, [str(test_path.relative_to(root))])   # the original is on disk
            ok, why = codemind_regression.reproduces(str(result.get("summary", "")))
            if ok:
                logger.info("CodeMind: her regression test for %s was wrong; corrected, and it still fails "
                            "on the original (%s)", file_path, why)
                rounds.has_test(new, str(result.get("output", "")))
                rounds.test_rewritten = True
                return True
            test_path.write_text(old, encoding="utf-8")
        logger.info("CodeMind: the corrected test for %s wasn't usable (%s); the old one stays", file_path,
                    why if not ok else "it is the same")
        return False

    def _codemind_undo_unproven(self) -> None:
        """Put back every file whose patch hasn't passed its checks, and remove
        its regression test. Until 2026-12-14 a wake between applying a patch
        and proving it left the patch in the candidate."""
        for path, original in getattr(self, "_codemind_unproven", {}).items():
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(original)
                logger.info("CodeMind: %s restored; its patch wasn't proven yet", path)
            except OSError:
                logger.error("CodeMind: could not restore %s (backup beside it)", path, exc_info=True)
        self._codemind_unproven = {}
        test = getattr(self, "_codemind_new_test", None)
        if test:
            Path(test).unlink(missing_ok=True)
        self._codemind_new_test = None

    @staticmethod
    def _codemind_documents(cfg: dict, file_path: str, issue: str) -> str:
        """Sections of her library about the code being fixed, for the fix
        prompt (nr5h.1.1, codemind_docs); CODEMIND.documents_budget tokens,
        0 for none. Never fails a fix."""
        try:
            from gaia_common.utils import codemind_docs
            budget = int(cfg.get("documents_budget", codemind_docs.DEFAULT_BUDGET))
            knowledge = Path(os.environ.get("CODEMIND_KNOWLEDGE_DIR", "/knowledge"))
            docs = codemind_docs.fetch(file_path, issue, knowledge, budget)
            if docs:
                logger.info("CodeMind: %d document section(s) about %s in the prompt",
                            docs.count("\n--- "), os.path.basename(file_path))
            return docs
        except Exception:
            logger.warning("CodeMind: documents for %s not fetched", file_path, exc_info=True)
            return ""

    @staticmethod
    def _codemind_enter_detection(engine) -> bool:
        """Bring the engine to ANALYZE for the next detection (3qhn).

        start_cycle leaves the first detection at DETECT; every later one
        starts where the one before stopped (usually IDLE, sometimes ANALYZE
        or PROPOSE when it was skipped part-way), and IDLE → PROPOSE is not a
        transition. Every state may go to IDLE, so: back to IDLE if needed,
        then DETECT, then ANALYZE. False (logged) if the engine refused one.
        """
        from gaia_common.utils.codemind_engine import CodeMindState
        if engine.state != CodeMindState.DETECT:
            if engine.state != CodeMindState.IDLE and not engine.transition(CodeMindState.IDLE):
                return False
            if not engine.transition(CodeMindState.DETECT):
                return False
        if not engine.transition(CodeMindState.ANALYZE):
            logger.warning("CodeMind: could not start analysis of a detection; skipped")
            return False
        return True

    @staticmethod
    def _codemind_rounds(engine, cfg: dict, detection: dict, file_path: str, issue: str,
                         original: str, shown: str):
        """The tries at this fix (codemind_rounds), or None when CODEMIND.rounds
        isn't set (then one plain try, and one more when its tests fail)."""
        rc = cfg.get("rounds")
        if not rc or not (cfg.get("patch_mode", True) or shown != original):
            return None
        from gaia_common.utils.codemind_rounds import FixRounds
        symbol = (detection.get("metadata") or {}).get("symbol", "")
        tools = bool(rc.get("tools", False))
        rounds = None
        documents = SleepTaskScheduler._codemind_documents(cfg, file_path, issue)

        def show(code: str) -> str:
            if tools:   # nr5h: a long file folded around what she works on (CFR for code)
                from gaia_common.utils.codemind_edit import code_view
                return code_view(code, focus={symbol, *(rounds.focus if rounds is not None else ())})[0]
            if code == original:
                return shown
            if len(code) <= 30000:
                return code
            from gaia_common.utils.codemind_issues import excerpt
            return excerpt(code, symbol) or ""
        rounds = FixRounds(
            issue, original, show=show, temps=rc.get("temperatures") or [0.6],
            make_prompt=lambda text, code: engine.build_fix_prompt(
                file_path=file_path, issue_description=text, file_content=code, patch_mode=True, tools=tools,
                documents=documents),
            fuzzy=bool(rc.get("fuzzy_patch", True)), build_on=bool(rc.get("build_on", True)), tools=tools)
        return rounds

    def _codemind_think(self, prompt: str, temperature: float, rc: dict, close: str = "") -> str | None:
        """Prime's answer after thinking first, the way she practises. Streamed:
        a wake is seen within a chunk, and the engine's proxy gives up on a
        silent answer after 300 s. None when Prime can't answer (the detection
        is then kept for later)."""
        from gaia_common.utils.codemind_rounds import CLOSE_LINE
        from gaia_core.models.vllm_remote_model import no_wake
        pool = self.model_pool.models if self.model_pool is not None else {}
        model = pool.get("gpu_prime") or pool.get("prime")
        adapter = rc.get("adapter") or ""
        budget, room = int(rc.get("thinking_budget", 3072)), int(rc.get("answer_tokens", 2048))
        if model is not None and hasattr(model, "create_chat_completion_with_adapter"):
            try:
                for _ in range(3):
                    kwargs = dict(
                        messages=[{"role": "user", "content": prompt}], max_tokens=budget + room,
                        temperature=temperature, top_p=0.9, stream=True,  # 0.9: the engine's own, as practised
                        chat_template_kwargs={"enable_thinking": True, "native_thinking": True,
                                              "thinking_budget": budget, "thinking_close_text": close or CLOSE_LINE})
                    text, held = [], True
                    with no_wake():
                        chunks = (model.create_chat_completion_with_adapter(adapter_name=adapter, **kwargs)
                                  if adapter else model.create_chat_completion(**kwargs))
                        try:
                            for chunk in chunks:
                                self.check_interrupted()
                                choice = (chunk.get("choices") or [{}])[0]
                                if choice.get("message"):   # the closing chunk repeats the whole answer
                                    held = not adapter or model.adapter_held(adapter)
                                    continue
                                text.append((choice.get("delta") or {}).get("content") or "")
                        finally:
                            chunks.close()
                    if held:
                        # what follows the thought, when the engine sent both
                        return "".join(text).rsplit("</think>", 1)[-1].strip()
                    logger.info("CodeMind: adapter %s was switched off during the answer; asking again", adapter)
                logger.warning("CodeMind: adapter %s won't stay on", adapter)
            except TaskInterruptedError:
                raise
            except Exception as e:  # noqa: BLE001 - Prime isn't there: keep the work
                logger.info("CodeMind: Prime couldn't answer (%s)", str(e)[:160])
        self._codemind_not_answered()
        return None

    def _codemind_not_answered(self) -> None:
        """No mind could propose: keep the detection being worked for later (a0aw.11)."""
        logger.warning("CodeMind: Prime isn't loaded to propose; kept for later")
        self._codemind_unavailable = True
        current = getattr(self, "_codemind_current", None)
        deferred = getattr(self, "_codemind_deferred", None)
        if current is not None and deferred is not None and all(current is not d for d in deferred):
            deferred.append(current)

    def _codemind_propose(self, prompt: str) -> str | None:
        """A fix proposal from Prime (with the code-architect adapter when it
        exists). Code is Prime's work, never Core's (Azrael, 2026-12-09); she
        isn't woken for it. When Prime can't answer, the detection being worked
        is kept for a later cycle (a0aw.11: one was dropped and the cycle said
        "complete"). Returns the proposed content, or None."""
        from gaia_core.models.vllm_remote_model import no_wake
        model = None
        if self.model_pool is not None:
            model = self.model_pool.models.get("gpu_prime") or self.model_pool.models.get("prime")
        if model is not None and hasattr(model, "create_chat_completion_with_adapter"):
            try:
                with no_wake():
                    result = model.create_chat_completion_with_adapter(
                        adapter_name="code-architect", messages=[{"role": "user", "content": prompt}],
                        max_tokens=4096, temperature=0.1)
                content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                return self._clean_code_response(content) if content and content.strip() else None
            except Exception as e:  # noqa: BLE001 - Prime isn't there: keep the work
                logger.info("CodeMind: Prime couldn't propose (%s)", str(e)[:160])
        self._codemind_not_answered()
        return None

    @staticmethod
    def _clean_code_response(content: str) -> str:
        """Strip markdown code fences and think tags from LLM response."""
        # Strip think tags
        import re
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        # Strip markdown code fences
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)

        return content

    # ------------------------------------------------------------------
    # wiki_doc_regen (DOC_GENERATION) — blueprint YAML → wiki markdown
    # ------------------------------------------------------------------

    @property
    def _BLUEPRINTS_DIR(self) -> str:
        return str(Path(self.config.KNOWLEDGE_DIR) / "blueprints")

    @property
    def _WIKI_AUTO_DIR(self) -> str:
        return str(Path(self.config.KNOWLEDGE_DIR) / "wiki_auto")

    def _run_wiki_doc_regen(self, **kwargs) -> None:
        """Publish the generated service pages to the wiki.

        The pages come from knowledge/blueprints/generated/, which
        scripts/generate_inventory.py writes from the code and compose (rdq1,
        2026-12-01). This used to render the hand-kept blueprint YAMLs, a
        third description of each service; now the wiki shows the one that
        can't drift. Unchanged pages aren't rewritten.
        """
        src = Path(self._BLUEPRINTS_DIR) / "generated"
        out_dir = Path(self._WIKI_AUTO_DIR)
        if not src.is_dir():
            logger.info("Wiki doc regen: no generated pages at %s", src)
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        written = unchanged = 0
        keep = set()
        for page in sorted(src.glob("*.md")):
            name = "index.md" if page.name == "README.md" else page.name
            keep.add(name)
            text = page.read_text(encoding="utf-8")
            dst = out_dir / name
            if dst.exists() and dst.read_text(encoding="utf-8") == text:
                unchanged += 1
                continue
            self._atomic_write(dst, text)
            written += 1
        for old in out_dir.glob("*.md"):   # pages of services that no longer exist
            if old.name not in keep:
                old.unlink(missing_ok=True)
        logger.info("Wiki doc regen: %d written, %d unchanged", written, unchanged)

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        """Write content atomically via tmp file + os.replace."""
        tmp_path = path.with_suffix(".tmp")
        try:
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(str(tmp_path), str(path))
        except Exception:
            # Clean up tmp on failure
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------
    # knowledge_research (KNOWLEDGE_ACQUISITION) — fill knowledge gaps
    # ------------------------------------------------------------------
    #
    # 0nyl (2026-12-23): this never worked. It posted method="tools/call" with
    # {name, arguments}, which gaia-mcp rejects (GAIA-MCP-021); it read
    # result.content as a list of text items (web_search answers
    # result.results[{url, trust_tier}], web_fetch result.content as a string);
    # and it wrote to /knowledge/research, a read-only mount in gaia-core, and
    # indexed in-process into the vector store, which gaia-study alone writes.
    # Seeds were archived with nothing researched.
    #
    # Now: the MCP calls are study_syllabus.search_url / fetch (method=<tool>,
    # params=<arguments>, the shape that works); what she reads is saved as a
    # study note under /knowledge/studies/sleep_research/notes/ (writable, and
    # read by knowledge_router._query_studies and the "studies" index, whose
    # doc_glob is */notes/*.md); and gaia-study adds each note to that index.

    RESEARCH_STUDY_SLUG = "sleep_research"
    RESEARCH_PAGE_CHARS = 8000

    def _research_notes_dir(self) -> Path:
        root = Path(os.environ.get("STUDY_DIR", "/knowledge/studies"))
        return root / self.RESEARCH_STUDY_SLUG / "notes"

    def _run_knowledge_research(self, **kwargs) -> None:
        """Research knowledge gaps identified by thought seeds.

        Reads unreviewed seeds with seed_type == "knowledge_gap", finds a page
        with her web_search (trusted sites only, or reliable too when
        EPISTEMIC_DRIVE.research_trusted_domains_only is false), reads it with
        web_fetch, saves it as a study note, and asks gaia-study to add it to
        the "studies" index. A seed is archived once it is answered or no
        acceptable page exists; when the lookup itself fails (MCP down, rate
        limit) it stays for the next cycle.

        No GPU needed — only HTTP calls and file I/O.
        """
        from gaia_core.cognition.thought_seed import (
            list_unreviewed_seeds,
            archive_seed,
        )

        ep_config = self.config.constants.get("EPISTEMIC_DRIVE", {})
        if not ep_config.get("enabled", True):
            logger.debug("Epistemic drive disabled, skipping knowledge research")
            return

        max_per_cycle = ep_config.get("max_research_per_cycle", 3)
        trusted_only = ep_config.get("research_trusted_domains_only", True)

        gap_seeds = [
            (path, data) for path, data in list_unreviewed_seeds()
            if data.get("seed_type") == "knowledge_gap"
        ]
        if not gap_seeds:
            logger.debug("No knowledge gap seeds to research")
            return

        logger.info("Knowledge research: %d gap seeds found, processing up to %d",
                    len(gap_seeds), max_per_cycle)

        notes_dir = self._research_notes_dir()
        try:
            notes_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning("Knowledge research: cannot create %s; skipping", notes_dir,
                           exc_info=True)
            return

        saved: List[str] = []
        for seed_path, seed_data in gap_seeds[:max_per_cycle]:
            self.check_interrupted()

            topic = self._gap_topic(seed_data.get("seed", ""))
            slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:60]
            if not slug:
                archive_seed(seed_path.name)
                continue

            filepath = notes_dir / f"{slug}.md"
            if filepath.exists():
                # Already read (and indexed) on an earlier night.
                archive_seed(seed_path.name)
                continue

            try:
                note = self._research_topic(topic, trusted_only)
            except Exception as e:
                # Couldn't look (MCP down, rate limit): keep the seed.
                logger.warning("Knowledge research: lookup failed for '%s': %s", topic, e)
                if "rate limit" in str(e).lower():
                    break
                continue

            if note:
                try:
                    filepath.write_text(note, encoding="utf-8")
                except OSError:
                    logger.warning("Knowledge research: could not write %s", filepath,
                                   exc_info=True)
                    continue
                logger.info("Knowledge research: saved %s", filepath)
                saved.append(str(filepath))
            else:
                logger.info("Knowledge research: no acceptable page for '%s'", topic)
            archive_seed(seed_path.name)

        if saved:
            for path in saved:
                self._index_study_note(path)
            try:
                from gaia_core.cognition.council_notes import CouncilNoteManager
                cn = CouncilNoteManager(self.config)
                cn.write_note(
                    user_prompt="[System] Knowledge research complete",
                    lite_response=(
                        f"Researched {len(saved)} knowledge gap(s) during sleep. "
                        f"Pages read were saved as study notes in {notes_dir} "
                        f"(the 'studies' knowledge base)."
                    ),
                    escalation_reason="New auto-researched knowledge available",
                    session_id="sleep-knowledge-research",
                )
            except Exception:
                logger.debug("Could not write council note for knowledge research",
                             exc_info=True)

        logger.info("Knowledge research complete: %d topics researched", len(saved))

    @staticmethod
    def _gap_topic(seed_text: str) -> str:
        """The topic from a 'Knowledge gap — <topic>' seed."""
        topic = seed_text or ""
        if "—" in topic:
            topic = topic.split("—", 1)[1].strip()
        elif "-" in topic and topic.lower().startswith("knowledge gap"):
            topic = topic.split("-", 1)[1].strip()
        return topic.rstrip(". ").strip()

    def _research_topic(self, topic: str, trusted_only: bool = True) -> str:
        """A study note (markdown) for `topic` from the first acceptable page
        her web_search finds, read with web_fetch; "" when no page qualifies.
        Raises when the search or fetch itself fails."""
        from gaia_core.cognition import study_syllabus as ss

        tiers = ("trusted",) if trusted_only else ("trusted", "reliable")
        url = ss.search_url(topic, tiers=tiers)
        if not url:
            return ""
        title, page = ss.fetch(url)
        page = ss.section(page or "", url).strip()
        if not page:
            return ""
        if len(page) > self.RESEARCH_PAGE_CHARS:
            page = page[:self.RESEARCH_PAGE_CHARS] + "\n\n[...truncated]"
        # Header as study_syllabus writes it: knowledge_router._study_header
        # reads '# topic' and 'Source: url', and drops 'Unit:' from the body.
        return (
            f"# {topic}\n\nSource: {url}\nUnit: sleep research\n\n"
            + (f"Page: {title}\n\n" if title else "")
            + f"{page}\n"
        )

    def _index_study_note(self, filepath: str) -> bool:
        """Ask gaia-study (the vector store's only writer) to add one note to
        the "studies" index. /index/add, not /index/build: one new note
        doesn't need every study re-embedded. (Both chunk and honour the
        studies doc_glob, */notes/*.md, since e0db.)"""
        import urllib.request

        study_url = os.getenv("STUDY_ENDPOINT", "http://gaia-study:8766")
        try:
            req = urllib.request.Request(
                f"{study_url}/index/add",
                data=_json.dumps({"knowledge_base_name": "studies",
                                  "file_path": filepath}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
            logger.info("Knowledge research: indexed %s in studies", filepath)
            return True
        except Exception as e:
            logger.warning("Knowledge research: indexing %s failed: %s", filepath, e)
            return False

    def _run_code_evolution(self, **kwargs) -> None:
        """Generate code evolution snapshot for temporal self-awareness."""
        # a57i: no serenity gate. This only writes a snapshot of how her code
        # has changed (self-awareness), not a change to it -- the gate kept
        # it from ever running, as it did penpal (2wr).
        try:
            from gaia_common.utils.code_evolution import generate_code_evolution_snapshot

            shared_dir = os.getenv("SHARED_DIR", "/shared")
            output_path = os.path.join(shared_dir, "self_model", "code_evolution.md")
            generate_code_evolution_snapshot(
                project_root="/gaia/GAIA_Project",
                output_path=output_path,
            )
            logger.info("Code evolution snapshot generated at %s", output_path)
        except Exception:
            logger.error("Code evolution snapshot failed", exc_info=True)
            raise

    def _emit_task_exec(
        self, task_id: str, task_type: str, elapsed: float, success: bool, error: str = "",
    ) -> None:
        """Emit a task_exec event to the timeline store (best-effort)."""
        if self._timeline is not None:
            try:
                data = {
                    "task_id": task_id,
                    "task_type": task_type,
                    "duration_s": round(elapsed, 1),
                    "success": success,
                }
                if error:
                    data["error"] = error[:200]
                self._timeline.append("task_exec", data)
            except Exception:
                logger.debug("Timeline task_exec emit failed", exc_info=True)

    # ------------------------------------------------------------------
    # Samvega Introspection
    # ------------------------------------------------------------------

    def _run_samvega_introspection(self, **kwargs) -> None:
        """Review unreviewed samvega artifacts, boost repeated patterns, flag tier-5."""
        from gaia_core.cognition.samvega import (
            list_unreviewed_artifacts,
            update_artifact,
        )
        from datetime import datetime, timezone
        from collections import defaultdict

        artifacts = list_unreviewed_artifacts()
        if not artifacts:
            logger.info("Samvega introspection: no unreviewed artifacts")
            return

        samvega_cfg = self.config.constants.get("SAMVEGA", {})
        tier5_threshold = samvega_cfg.get("tier5_promotion_threshold", 0.7)
        repeated_boost = samvega_cfg.get("weight_multipliers", {}).get("repeated_domain", 1.3)

        # Group by root_cause for cluster detection
        clusters: dict[str, list[tuple]] = defaultdict(list)
        for path, data in artifacts:
            rc = data.get("root_cause", "").strip().lower()
            clusters[rc].append((path, data))

        self.check_interrupted()

        reviewed = 0
        promoted = 0
        now_iso = datetime.now(timezone.utc).isoformat()

        for root_cause, group in clusters.items():
            is_cluster = len(group) >= 2
            for path, data in group:
                if is_cluster:
                    boosted = min(1.0, data.get("weight", 0) * repeated_boost)
                    data["weight"] = boosted

                data["reviewed"] = True
                data["reviewed_at"] = now_iso

                if data.get("weight", 0) >= tier5_threshold:
                    data["promoted_to_tier5"] = True
                    promoted += 1

                update_artifact(path.name, data)
                reviewed += 1

        logger.info(
            "Samvega introspection: reviewed %d artifacts, %d promoted to tier-5, %d clusters",
            reviewed, promoted, sum(1 for g in clusters.values() if len(g) >= 2),
        )

    # ------------------------------------------------------------------
    # Tier 5 Retrainable Memory
    # ------------------------------------------------------------------
    # Samvega → KV Cache Fold
    # ------------------------------------------------------------------

    def _run_samvega_kv_fold(self, **kwargs) -> None:
        """Fold samvega corrections into the KV prefix cache.

        Queries high-weight unreviewed artifacts, formats as correction context,
        injects into the engine's prefix cache, and saves the updated state.
        This creates a persistent correction layer — learning without training.
        """
        try:
            from gaia_core.cognition.sleep_tasks.samvega_kv_fold import run_samvega_kv_fold
            result = run_samvega_kv_fold()
            logger.info("Samvega KV fold: %s", result)
        except Exception:
            logger.error("Samvega KV fold failed", exc_info=True)

    # ------------------------------------------------------------------

    def _run_self_improve(self) -> None:
        """One step of her self-improvement loop (self_improve.tick)."""
        from gaia_core.cognition import self_improve
        from gaia_core.cognition.self_review import chat_generator
        gen = chat_generator(self.model_pool, max_tokens=200, temperature=0.2) if self.model_pool else None
        state = self_improve.tick(gen)
        logger.info("self_improve: stage %s", state.get("stage"))

    def _run_tier5_training(self) -> None:
        """Translate promoted Samvega artifacts → QLoRA training pairs, trigger micro-training."""
        from gaia_core.cognition.samvega import list_tier5_artifacts, update_artifact
        from gaia_core.cognition.tier5_translator import (
            translate_artifact_to_pair,
            filter_already_known,
            write_delta_and_portable_soul,
        )

        artifacts = list_tier5_artifacts()
        if not artifacts:
            logger.info("Tier5 training: no untranslated tier-5 artifacts")
            return

        # Gate first (rdq1.7): with automatic training retired, every run (each
        # 5 min) re-translated all pending artifacts, loaded an embedder and ran
        # the pre-eval filter, then stopped at the gate without marking them.
        # They stay pending until training is turned back on.
        from gaia_common.utils.training_gate import auto_training_enabled
        if not auto_training_enabled("tier-5 micro-training"):
            return

        samvega_cfg = self.config.constants.get("SAMVEGA", {})
        t5_cfg = samvega_cfg.get("tier5_training", {})
        if not t5_cfg.get("enabled", True):
            logger.info("Tier5 training: disabled in config")
            return

        # Step 1: Translate artifacts to training pairs
        pairs = []
        for path, data in artifacts:
            pair = translate_artifact_to_pair(data)
            if pair.get("output"):
                pairs.append(pair)

        if not pairs:
            logger.info("Tier5 training: no valid pairs after translation")
            return

        logger.info("Tier5 training: translated %d artifacts into %d pairs", len(artifacts), len(pairs))

        # Step 2: Pre-eval filter (discard what the model already knows)
        similarity_threshold = t5_cfg.get("pre_eval_similarity_threshold", 0.85)
        pairs = filter_already_known(pairs, self.model_pool, similarity_threshold)

        if not pairs:
            logger.info("Tier5 training: all pairs filtered (model already knows them)")
            # Mark artifacts as translated even if filtered — they're not useful
            for path, data in artifacts:
                data["translated_to_training"] = True
                update_artifact(path.name, data)
            return

        # Step 3: Write delta + Portable Soul
        delta_path = t5_cfg.get("delta_path", "/knowledge/curricula/self-model/gaia_delta.jsonl")
        soul_path = t5_cfg.get("portable_soul_path", "/knowledge/curricula/self-model/gaia_persona_training.jsonl")
        delta, new_soul_count = write_delta_and_portable_soul(pairs, delta_path, soul_path)

        # Step 4: Trigger micro-training via gaia-study
        epoch_threshold = t5_cfg.get("epoch_threshold", 20)
        default_epochs = t5_cfg.get("default_epochs", 3)
        fallback_max_steps = t5_cfg.get("fallback_max_steps", 50)

        # Find existing adapter to resume from
        adapter_base = Path("/models/lora_adapters/tier1_global")
        existing_adapter = None
        for candidate_name in ("gaia_persona_v1", "gaia_identity"):
            candidate_path = adapter_base / candidate_name
            if (candidate_path / "adapter_config.json").exists():
                existing_adapter = str(candidate_path)
                break

        payload = {
            "adapter_name": "gaia_persona_v1",
            "documents": [str(delta)],
            "tier": 1,
            "pillar": "identity",
            "description": f"Tier5 micro-training: {len(pairs)} samvega corrections",
            "resume_from": existing_adapter,
            "tags": ["tier5_training", "samvega_correction"],
        }

        if len(pairs) <= epoch_threshold:
            payload["num_train_epochs"] = default_epochs
        else:
            payload["max_steps"] = fallback_max_steps

        study_url = os.getenv("STUDY_ENDPOINT", "http://gaia-study:8766")
        try:
            import urllib.request
            import urllib.error
            req = urllib.request.Request(
                f"{study_url}/study/start",
                data=_json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp_data = _json.loads(resp.read().decode())
                logger.info("Tier5 training triggered: %s", resp_data)
        except urllib.error.HTTPError as e:
            if e.code == 409:
                logger.info("Tier5 training: gaia-study already training, will retry next cycle")
                return  # Don't mark artifacts — retry next cycle
            else:
                logger.warning("Tier5 training: HTTP error %s %s", e.code, e.reason)
                return
        except Exception as e:
            logger.warning("Tier5 training: could not reach gaia-study: %s", e)
            return

        # Step 5: Mark source artifacts as translated
        for path, data in artifacts:
            data["translated_to_training"] = True
            update_artifact(path.name, data)

        logger.info(
            "Tier5 training complete: %d pairs sent, %d new soul entries",
            len(pairs), new_soul_count,
        )

    # ------------------------------------------------------------------
    # adversarial_resilience_drill (RESILIENCE_DRILL)
    # ------------------------------------------------------------------

    def _request_monkey_drill(self) -> None:
        """Ask gaia-monkey for a container drill on the candidate stack.

        Runs in a thread: the drill stops and restarts each candidate (a
        couple of minutes), and a wake signal must not wait on it.
        """
        import threading

        import httpx

        url = os.getenv("MONKEY_URL", "http://gaia-monkey:6420").rstrip("/") + "/chaos/inject"

        def _fire():
            try:
                r = httpx.post(url, json={"drill_types": ["container"]}, timeout=300)
                body = r.json()
                done = [f"{d.get('service')}={d.get('status')}" for d in body.get("drill_results", [])]
                logger.info("Monkey drill: %s; serenity %s", ", ".join(done) or body.get("error"),
                            body.get("serenity"))
            except Exception as exc:
                logger.warning("Monkey drill request failed: %s", exc)

        threading.Thread(target=_fire, name="monkey-drill", daemon=True).start()
        logger.info("Resilience drill: asked gaia-monkey for a container drill (not yet Serene)")

    def _run_adversarial_resilience_drill(self, **kwargs) -> None:
        """Ask gaia-monkey for a container drill on the candidates while she
        sleeps, until she is Serene (SERENITY_DRILLS=1).

        hktt.9: this used to take a candidate checkpoint every hour and then
        log "fix-generation stub — no changes made": the hypothesis/patch
        phases were never written, so the snapshot guarded nothing. Retired.
        Serene itself now comes from gaia-monkey's Serenity run (the doctor
        schedules it), not from these drills: they are practice, and being
        Serene no longer unlocks any auto-approve (hktt.8).
        """
        self.check_interrupted()

        # Chaos only from a clean baseline
        from gaia_common.utils.immune_system import is_system_irritated
        if is_system_irritated():
            logger.info("Resilience drill: system is irritated — skipping (heal first)")
            return

        if os.getenv("SERENITY_DRILLS", "0") == "1" and not self._is_serene():
            self._request_monkey_drill()

    # ------------------------------------------------------------------
    # DocSentinel — Living Documentation (Phase 6)
    # ------------------------------------------------------------------

    def _run_doc_sentinel_glossary(self, **kwargs) -> None:
        """Mine proposals and council chamber for technical terms.

        Updates auto/glossary.md in the wiki auto-generated directory.
        Pure file I/O + regex — no LLM inference required.
        """
        try:
            from gaia_common.utils.doc_sentinel import DocSentinel
            sentinel = DocSentinel()
            path = sentinel.mine_glossary()
            logger.info("DocSentinel glossary: updated %s", path)
        except Exception:
            logger.error("DocSentinel glossary mining failed", exc_info=True)

    def _run_doc_sentinel_catalog(self, **kwargs) -> None:
        """Fetch capability list from gaia-mcp and generate catalog.

        Calls the MCP JSON-RPC list_tools_full endpoint, then generates
        auto/capabilities.md from the result.
        """
        try:
            from gaia_common.utils.doc_sentinel import DocSentinel

            # Fetch limb list from gaia-mcp via JSON-RPC
            limbs = self._fetch_capability_list()

            sentinel = DocSentinel()
            path = sentinel.generate_capability_catalog(limbs)
            logger.info("DocSentinel catalog: updated %s (%d limbs)", path, len(limbs or []))
        except Exception:
            logger.error("DocSentinel catalog generation failed", exc_info=True)

    def _fetch_capability_list(self) -> list:
        """Fetch the list of registered capabilities from gaia-mcp."""
        import json
        from urllib.request import Request, urlopen

        mcp_endpoint = os.environ.get("MCP_ENDPOINT", "http://gaia-mcp:8765/jsonrpc")
        payload = json.dumps({
            "jsonrpc": "2.0",
            "method": "list_tools_full",
            "params": {},
            "id": "doc_sentinel_catalog",
        }).encode()
        req = Request(mcp_endpoint, data=payload, headers={"Content-Type": "application/json"})

        with urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())

        # list_tools_full returns domain schemas — flatten to limb list
        # Schema: {domain: {description, params: {action: {enum: [...]}}, sensitive_actions: [...]}}
        domains = result.get("result", result)
        if isinstance(domains, dict):
            limbs = []
            for domain, domain_data in domains.items():
                if not isinstance(domain_data, dict):
                    continue
                desc = domain_data.get("description", "")
                sensitive_actions = set(domain_data.get("sensitive_actions", []))
                # Extract actions from params.action.enum
                action_enum = (
                    domain_data.get("params", {})
                    .get("action", {})
                    .get("enum", [])
                )
                for action_name in action_enum:
                    limbs.append({
                        "domain": domain,
                        "action": action_name,
                        "source": "static",
                        "sensitive": action_name in sensitive_actions,
                        "legacy_name": "",
                        "description": desc[:100] if isinstance(desc, str) else "",
                    })
            return limbs
        return []
