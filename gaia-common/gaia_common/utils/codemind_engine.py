"""CodeMind Engine — GAIA's autonomous self-improvement state machine.

Implements the DETECT → ANALYZE → PROPOSE → VALIDATE → APPLY → VERIFY → PROMOTE
loop with circuit breaker, scope tier enforcement, and safety gates at every stage.

All operations target candidates/ only (Production Lock). Promotion requires
separate approval for vital organs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("GAIA.CodeMind")


# ── State Machine ────────────────────────────────────────────────────────


def _uses_block(uses: str) -> str:
    """What the code imports from the rest of the code base, as defined there."""
    return (f"\n\nWHAT IT IMPORTS FROM THE REST OF THE CODE (as defined there):\n```python\n{uses}\n```"
            if uses else "")

class CodeMindState(str, Enum):
    IDLE = "IDLE"
    DETECT = "DETECT"
    ANALYZE = "ANALYZE"
    PROPOSE = "PROPOSE"
    VALIDATE = "VALIDATE"
    APPLY = "APPLY"
    VERIFY = "VERIFY"
    PROMOTE = "PROMOTE"


class ScopeTier(int, Enum):
    """What CodeMind can touch — higher tier = more dangerous."""
    TIER1_AUTO = 1        # Knowledge, config, curriculum
    TIER2_SUPERVISED = 2  # Candidate Python code
    TIER3_GATED = 3       # Promotion to production


class TriggerSource(str, Enum):
    USER_REQUEST = "user_request"
    IMMUNE_IRRITATION = "immune_irritation"
    DRIFT_DETECTION = "drift_detection"
    SLEEP_CYCLE = "sleep_cycle"


# Files that require Azrael approval before promotion
VITAL_ORGANS = frozenset({
    "main.py", "agent_core.py", "mcp_client.py", "tools.py", "immune_system.py",
})

# Tier 1: auto-approvable paths (knowledge, config, curriculum)
TIER1_PATTERNS = (
    "/knowledge/", "/curricula/", "gaia_constants.json",
    "/awareness/", "/personas/",
)


@dataclass
class CodeMindChange:
    """A single proposed change within a cycle."""
    file_path: str
    issue: str
    scope_tier: int
    diff_summary: str = ""
    validation_result: Optional[Dict[str, Any]] = None
    applied: bool = False
    verified: bool = False
    promoted: bool = False
    error: Optional[str] = None


@dataclass
class CycleContext:
    """Tracks state for a single CodeMind cycle."""
    cycle_id: str = ""
    trigger: str = ""
    state: str = CodeMindState.IDLE.value
    started_at: str = ""
    changes: List[Dict[str, Any]] = field(default_factory=list)
    dry_run: bool = True
    errors: List[str] = field(default_factory=list)


# ── Configuration ────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "enabled": False,
    "max_changes_per_cycle": 3,
    "auto_promote": False,
    "dry_run": True,
    "write_regression_test": True,  # a0aw.8: write+prove a test alongside the fix
    "replay_check": True,  # a0aw.3: resend the offending turn to the candidate
    "scope_tiers": {
        "tier1_auto": True,
        "tier2_supervised": True,
        "tier3_gated": False,
    },
    "validation": {
        "py_compile": True,
        "ruff": True,
        "ast_parse": True,
        "pytest": True,  # a0aw.2: the touched module's tests, in the candidate (VERIFY)
    },
    "triggers": {
        "sleep_cycle": True,
        "immune_irritation": True,
        "drift_detection": False,
        "user_request": True,
    },
    "cognitive_battery_gate": 0.85,
    "regression_threshold": 0.05,
}


def _load_config(constants: dict | None = None) -> dict:
    """Merge CODEMIND block from constants with defaults."""
    cfg = dict(DEFAULT_CONFIG)
    if constants and "CODEMIND" in constants:
        user_cfg = constants["CODEMIND"]
        for k, v in user_cfg.items():
            if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


# ── Scope Classification ────────────────────────────────────────────────

def classify_scope(file_path: str) -> ScopeTier:
    """Determine the scope tier for a given file path."""
    norm = file_path.replace("\\", "/")
    for pattern in TIER1_PATTERNS:
        if pattern in norm:
            return ScopeTier.TIER1_AUTO
    if "/candidates/" in norm or norm.startswith("candidates/"):
        return ScopeTier.TIER2_SUPERVISED
    return ScopeTier.TIER3_GATED


def is_vital_organ(file_path: str) -> bool:
    """Check if a file is a vital organ requiring Azrael approval: a vital
    basename, or a protected repo path (gaia_common.utils.protected_paths)."""
    from gaia_common.utils.protected_paths import is_protected
    return Path(file_path).name in VITAL_ORGANS or is_protected(file_path)


# ── Circuit Breaker ──────────────────────────────────────────────────────

class CircuitBreaker:
    """Limits changes per cycle to prevent runaway self-modification."""

    def __init__(self, max_changes: int = 3):
        self.max_changes = max_changes
        self._count = 0
        self._tripped = False

    def increment(self) -> bool:
        """Record a change. Returns True if still within limits."""
        self._count += 1
        if self._count >= self.max_changes:
            self._tripped = True
            logger.warning(
                "Circuit breaker tripped: %d/%d changes",
                self._count, self.max_changes,
            )
        return not self._tripped

    def is_tripped(self) -> bool:
        return self._tripped

    def reset(self) -> None:
        self._count = 0
        self._tripped = False

    @property
    def remaining(self) -> int:
        return max(0, self.max_changes - self._count)

    def status(self) -> dict:
        return {
            "count": self._count,
            "max": self.max_changes,
            "remaining": self.remaining,
            "tripped": self._tripped,
        }


# ── Engine ───────────────────────────────────────────────────────────────

class CodeMindEngine:
    """State machine for autonomous code improvement cycles."""

    VALID_TRANSITIONS = {
        CodeMindState.IDLE: {CodeMindState.DETECT},
        CodeMindState.DETECT: {CodeMindState.ANALYZE, CodeMindState.IDLE},
        CodeMindState.ANALYZE: {CodeMindState.PROPOSE, CodeMindState.IDLE},
        CodeMindState.PROPOSE: {CodeMindState.VALIDATE, CodeMindState.IDLE},
        # a0aw.14: a rejected try goes back to PROPOSE with the reason
        CodeMindState.VALIDATE: {CodeMindState.APPLY, CodeMindState.PROPOSE, CodeMindState.IDLE},
        CodeMindState.APPLY: {CodeMindState.VERIFY, CodeMindState.IDLE},
        # a0aw.2: failed tests send the fix back to PROPOSE
        CodeMindState.VERIFY: {CodeMindState.PROMOTE, CodeMindState.PROPOSE, CodeMindState.IDLE},
        CodeMindState.PROMOTE: {CodeMindState.IDLE},
    }

    # Shared adapter with code-architect persona — same coding skill, different context
    ADAPTER_NAME = "code-architect"

    def __init__(self, constants: dict | None = None):
        self.config = _load_config(constants)
        self.state = CodeMindState.IDLE
        self.circuit_breaker = CircuitBreaker(self.config["max_changes_per_cycle"])
        self._current_cycle: Optional[CycleContext] = None
        self._changelog_path = os.environ.get(
            "CODEMIND_CHANGELOG_PATH",
            "/shared/codemind/changelog.jsonl",
        )

    # ── State transitions ────────────────────────────────────────────

    def transition(self, new_state: CodeMindState) -> bool:
        """Attempt a state transition. Returns False if invalid."""
        if new_state not in self.VALID_TRANSITIONS.get(self.state, set()):
            logger.error(
                "Invalid transition: %s → %s", self.state.value, new_state.value,
            )
            return False
        old = self.state
        self.state = new_state
        if self._current_cycle:
            self._current_cycle.state = new_state.value
        logger.debug("CodeMind: %s → %s", old.value, new_state.value)
        return True

    def reset(self) -> None:
        """Return to IDLE and reset circuit breaker."""
        self.state = CodeMindState.IDLE
        self.circuit_breaker.reset()
        self._current_cycle = None

    # ── Scope enforcement ────────────────────────────────────────────

    def is_scope_allowed(self, file_path: str) -> bool:
        """Check if the engine's config allows changes at this scope tier."""
        tier = classify_scope(file_path)
        tier_map = {
            ScopeTier.TIER1_AUTO: "tier1_auto",
            ScopeTier.TIER2_SUPERVISED: "tier2_supervised",
            ScopeTier.TIER3_GATED: "tier3_gated",
        }
        key = tier_map.get(tier, "tier3_gated")
        return self.config["scope_tiers"].get(key, False)

    # ── Trigger gate ─────────────────────────────────────────────────

    def is_trigger_allowed(self, source: TriggerSource) -> bool:
        """Check if this trigger source is enabled in config."""
        return self.config["triggers"].get(source.value, False)

    # ── Cycle management ─────────────────────────────────────────────

    def start_cycle(self, trigger: TriggerSource, context: str = "") -> CycleContext:
        """Begin a new CodeMind cycle."""
        now = datetime.now(timezone.utc)
        cycle = CycleContext(
            cycle_id=f"cm-{now.strftime('%Y%m%d-%H%M%S')}",
            trigger=trigger.value,
            state=CodeMindState.DETECT.value,
            started_at=now.isoformat(),
            dry_run=self.config["dry_run"],
        )
        self._current_cycle = cycle
        self.circuit_breaker.reset()
        self.transition(CodeMindState.DETECT)
        logger.info(
            "CodeMind cycle started: %s (trigger=%s, dry_run=%s)",
            cycle.cycle_id, trigger.value, cycle.dry_run,
        )
        return cycle

    def record_change(self, change: CodeMindChange) -> None:
        """Record a change in the current cycle and increment circuit breaker."""
        if self._current_cycle:
            self._current_cycle.changes.append(asdict(change))
        self.circuit_breaker.increment()

    def end_cycle(self, outcome: str = "complete") -> dict:
        """Finalize and log the cycle."""
        if self.state != CodeMindState.IDLE:  # each detection already returns to IDLE
            self.transition(CodeMindState.IDLE)
        result = {
            "cycle_id": self._current_cycle.cycle_id if self._current_cycle else "unknown",
            "outcome": outcome,
            "changes_count": len(self._current_cycle.changes) if self._current_cycle else 0,
            "dry_run": self._current_cycle.dry_run if self._current_cycle else True,
            "errors": self._current_cycle.errors if self._current_cycle else [],
        }
        # Write to changelog
        if self._current_cycle:
            self._write_changelog(result)
        self.reset()
        return result

    # ── Fix Prompt Construction ───────────────────────────────────────

    @staticmethod
    def build_fix_prompt(
        file_path: str,
        issue_description: str,
        file_content: str,
        suggestion: str = "",
        patch_mode: bool = False,
        tools: bool = False,
        documents: str = "",
    ) -> str:
        """Build the LLM prompt for CodeMind's PROPOSE stage.

        Uses the code-architect adapter but with a surgical fix context,
        not a generative blueprint context.

        patch_mode (s4r2): ask for SEARCH/REPLACE blocks instead of the
        complete file — output tokens shrink from O(file) to O(change),
        and untouched code physically cannot be mangled. Parsed/applied
        by gaia_common.utils.codemind_patch; callers fall back to
        whole-file mode when the patch fails to parse or apply.
        """
        suggestion_line = f"\nSUGGESTED APPROACH: {suggestion}" if suggestion else ""
        # nr5h.1.1: sections of her library about this code (codemind_docs), before the code
        suggestion_line += f"\n\n{documents.rstrip()}" if documents else ""
        if tools:
            # nr5h: she sizes the change and picks the tool (codemind_edit).
            from gaia_common.utils.codemind_edit import rules
            folded = "lines folded:" in file_content
            return f"""You are CodeMind, GAIA's code self-improvement layer. Fix the problem below. When a test fails, make it pass: fix every cause of the failure, not only the first error shown.

RULES:
- Change only what the fix needs, but fix all of it: if more than one thing makes it fail, fix each
- If the fix requires changes to multiple files, respond: CANNOT_FIX: requires multi-file change
- If the error is ambiguous, respond: CANNOT_FIX: <reason>

{rules(folded)}
FILE: {file_path}
ERROR: {issue_description}{suggestion_line}

CURRENT CODE:
```python
{file_content}
```

Respond with ONLY the SCOPE and TOOL lines and the edit. No explanation."""
        if patch_mode:
            return f"""You are CodeMind, GAIA's code self-improvement layer. Fix the problem below by emitting a surgical patch. When a test fails, make it pass: fix every cause of the failure, not only the first error shown.

RULES:
- Change only what the fix needs, but fix all of it: if more than one thing makes it fail, fix each
- Respond with one or more SEARCH/REPLACE blocks in EXACTLY this format:

<<<<<<< SEARCH
lines copied EXACTLY from the current code (including indentation)
=======
the replacement lines
>>>>>>> REPLACE

- The SEARCH text must match the current code character-for-character and appear exactly ONCE in the file — include enough surrounding lines to make it unique
- Do NOT rewrite code that isn't broken; keep each block as small as uniqueness allows
- If the fix requires changes to multiple files, respond: CANNOT_FIX: requires multi-file change
- If the error is ambiguous, respond: CANNOT_FIX: <reason>

FILE: {file_path}
ERROR: {issue_description}{suggestion_line}

CURRENT CODE:
```python
{file_content}
```

Respond with ONLY the SEARCH/REPLACE block(s). No markdown fences around them. No explanation."""
        return f"""You are CodeMind, GAIA's code self-improvement layer. Fix the problem below. When a test fails, make it pass: fix every cause of the failure, not only the first error shown.

RULES:
- Change only what the fix needs, but fix all of it: if more than one thing makes it fail, fix each
- Do NOT add comments, docstrings, or refactoring beyond the fix
- Do NOT reorganize code that isn't broken
- Prefer deletion over addition
- If the fix requires changes to multiple files, respond: CANNOT_FIX: requires multi-file change
- If the error is ambiguous, respond: CANNOT_FIX: <reason>

FILE: {file_path}
ERROR: {issue_description}{suggestion_line}

CURRENT CODE:
```python
{file_content}
```

Respond with ONLY the complete fixed file content. No markdown fences. No explanation.
Start with the first line of the file."""

    # ── Regression-Test Prompt Construction (a0aw.8) ────────────────────

    @staticmethod
    def build_regression_test_prompt(
        file_path: str,
        module: str,
        issue_description: str,
        file_content: str,
        patch_summary: str = "",
        uses: str = "",
    ) -> str:
        """Build the LLM prompt for CodeMind's regression-test step: a
        complete pytest module that reproduces the specific bug just fixed.

        Shown the SAME content the fix itself was shown (file_content may be
        an excerpt of one function for an oversized file, a0aw.7) so the test
        matches what the model actually reasoned about. The caller never
        trusts this as a safety boundary — it is AST-validated, then run
        against the untouched original before being trusted as proof of
        anything (if it doesn't fail there, it proves nothing and is
        discarded, never applied).
        """
        patch_line = f"\nTHE FIX JUST APPLIED: {patch_summary}" if patch_summary else ""
        # r5z1: the issue quoted the exact failing pair, and her test used two
        # identical short strings instead, plus a case of her own asserting
        # that "the Lighthouse" and "the Pharos" of Alexandria disagree — it
        # failed on the original for that wrong reason, and then failed both
        # fixes. The quoted text is the bug; list it so it can't be missed.
        quoted = [q for q in dict.fromkeys(re.findall(r'"([^"\n]{15,600})"', issue_description or ""))][:6]
        quoted_block = ("\n\nQUOTED IN THE BUG (the exact inputs and outputs that went wrong):\n"
                        + "\n".join(f'- "{q}"' for q in quoted)) if quoted else ""
        return f"""You are CodeMind, GAIA's code self-improvement layer. Write ONE regression test \
that reproduces the specific bug below — it must FAIL against the current (buggy) code shown, \
and would PASS once the fix is applied.

RULES:
- Output a COMPLETE, self-contained pytest module. No markdown fences, no explanation.
- It MUST import {module} (or call into it directly) and define at least one `def test_...`.
- Test the specific scenario in the bug description — do not write a generic smoke test.
- If the bug quotes inputs or outputs, build the failing case from them word for word: that exact case is the bug.
- Assert only what the bug description says should happen. Don't add cases of your own about what \
should differ: a wrong expectation fails for the wrong reason and blocks a correct fix.
- No mocks that bypass the buggy code path itself.
- Keep it short: one or two test functions, no fixtures beyond what's needed.
- If you can't write a test that actually exercises this bug, respond: NO_TEST: <reason>

FILE: {file_path}
MODULE: {module}
BUG: {issue_description}{patch_line}{quoted_block}

CURRENT CODE:
```python
{file_content}
```{_uses_block(uses)}

Respond with ONLY the complete test module source. No markdown fences. No explanation.
Start with the first line of the file (an import)."""

    @staticmethod
    def build_test_recheck_prompt(module: str, issue_description: str, file_content: str,
                                  fix: str, test_source: str, report: str, uses: str = "") -> str:
        """r5z1: the same fix came twice and only the test written for it
        fails: is the fix wrong, or the test? Her planted-bug trial
        (2026-12-14) threw a correct fix away three times on a test that
        faked the half-life in the wrong module and worked out 0.5 wrongly."""
        return f"""You are CodeMind, GAIA's code self-improvement layer. A fix for the bug below passes all the module's own \
tests, but fails the new test that was written from the bug's description. One of the two is wrong. Find out which.

Work through the test by hand: what does each line do, does anything it replaces reach the code being tested, and \
what does the bug's description say the result should be for exactly these inputs?

- If the test is right and the fix is wrong, respond: TEST_OK
- If the test is wrong, respond with the complete corrected test module. It must import {module}, fail on the code \
before the fix, and assert only what the bug's description says. Never weaken it just to make the fix pass.

BUG: {issue_description}

CODE BEFORE THE FIX:
```python
{file_content}
```{_uses_block(uses)}

THE FIX:
{fix}

THE NEW TEST:
```python
{test_source}
```

WHAT IT SAID WITH THE FIX IN PLACE:
{report}

Respond with ONLY TEST_OK or the test module source. No explanation."""

    # ── Capability-Skill Prompt Construction (9ar0) ─────────────────────

    @staticmethod
    def build_capability_skill_prompt(
        attempted_tool_name: str,
        attempted_tool_action: str,
        attempted_tool_params: dict,
        user_request: str,
    ) -> str:
        """Build the LLM prompt for drafting a real PLAYBOOK skill from a
        hallucinated-tool-call capability_gap seed (vp52 → 9ar0).

        Unlike build_fix_prompt/build_awareness_prompt, this authors NEW
        executable code, not a patch to existing code — the output is a
        complete, self-contained Python module implementing the capability
        the model reached for a nonexistent tool to get. The harness never
        trusts this prompt as the safety boundary: every response is
        AST-validated, statically lint-checked (skill_code_safety), and
        sandbox-executed in a subprocess before it's even written as a
        draft, and never wired into a live registry without a separate
        manual promotion step. No "cannot draft" option here: offered one, Prime
        took it every time, saying unit conversion needs an external API (33xl).
        """
        params_json = json.dumps(attempted_tool_params, default=str, indent=2)
        return f"""You are CodeMind, GAIA's code self-improvement layer. Core or Prime \
hallucinated a call to a tool that doesn't exist, because no real tool covers this \
request. Draft ONE real, self-contained skill that would have handled it.

CONTEXT — what was attempted and why it failed:
- Hallucinated tool: {attempted_tool_name} (action: {attempted_tool_action or "none"})
- Attempted call params: {params_json}
- Original user request: {user_request}

RULES:
- Output a COMPLETE, self-contained Python module — nothing outside it.
- It MUST define: def execute(params: dict) -> dict
- execute() must always return a dict with an "ok" key (True/False).
- Implement the capability directly (e.g. compose the requested text, do the
  requested calculation) — do not simulate calling other tools or services.
- Only stdlib imports. Do NOT import subprocess, socket, ctypes, or anything
  that spawns processes or opens network sockets.
- Do NOT call eval, exec, compile, or os.system/os.popen/os.exec*.
- Do NOT read or write files outside /tmp or /shared/scratch.
- If the request is too ambiguous to implement safely, return
  {{"ok": False, "error": "<clear reason>"}} rather than guessing.
- No comments explaining what you're doing, no docstring essays — a single
  one-line docstring on execute() is enough.

Respond with ONLY the Python module source. No markdown fences. No explanation.
Start with the first line of the file (an import or the function definition)."""

    # ── Awareness Prompt Construction ─────────────────────────────────

    @staticmethod
    def build_awareness_prompt(
        gap_description: str,
        current_awareness: str,
    ) -> str:
        """Build LLM prompt for awareness file additions (not code fixes).

        Used when CodeMind detects a capability_gap — generates a markdown
        addition to an awareness file rather than a code diff.
        """
        return f"""You are CodeMind, GAIA's self-awareness layer. A capability gap was detected.

RULES:
- Add a SINGLE concise markdown bullet or short paragraph to the awareness file
- State what GAIA CANNOT do or does NOT have access to
- Do NOT remove or modify existing content
- Do NOT add speculative capabilities — only document confirmed limitations
- Keep additions under 3 lines
- If this gap is already documented, respond: ALREADY_DOCUMENTED

GAP DETECTED:
{gap_description}

CURRENT AWARENESS FILE:
{current_awareness}

Respond with ONLY the new markdown content to APPEND (no fences, no explanation).
Start with a bullet point (- )."""

    # ── Changelog ────────────────────────────────────────────────────

    def _write_changelog(self, result: dict) -> None:
        """Append cycle result to changelog JSONL."""
        try:
            from gaia_common.utils.codemind_changelog import append_entry
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "cycle_id": result.get("cycle_id", "unknown"),
                "trigger": self._current_cycle.trigger if self._current_cycle else "",
                "outcome": result.get("outcome", "unknown"),
                "changes": self._current_cycle.changes if self._current_cycle else [],
                "dry_run": result.get("dry_run", True),
                "errors": result.get("errors", []),
            }
            append_entry(entry, self._changelog_path)
        except Exception as e:
            logger.warning("Failed to write changelog: %s", e)

    # ── Status ───────────────────────────────────────────────────────

    def status(self) -> dict:
        """Current engine status for dashboard/API."""
        return {
            "state": self.state.value,
            "enabled": self.config["enabled"],
            "dry_run": self.config["dry_run"],
            "auto_promote": self.config["auto_promote"],
            "circuit_breaker": self.circuit_breaker.status(),
            "current_cycle": asdict(self._current_cycle) if self._current_cycle else None,
            "scope_tiers": self.config["scope_tiers"],
            "triggers": self.config["triggers"],
        }
