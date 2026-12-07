"""rov4: no variable used before it is bound, in the organs a turn can't live without.

ruff can't see a local assigned in one branch and read after the if:
854c239 left _delib_intent bound only in an else, and every deliberation
with a reading raised and fell back to the slim path for ~25 min until
Simon Says caught it. pylint's flow checks can. This runs them over the
vital organs and the turn stages; the doctor runs this suite before it
deploys gaia-core, so a hit blocks the deploy.

Whole package: clean on 2026-12-06 too, but ~90 s; these files take ~10 s.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = "used-before-assignment,possibly-used-before-assignment,undefined-variable"
TARGETS = [
    "gaia_core/main.py",
    "gaia_core/cognition/agent_core.py",
    "gaia_core/cognition/turn",
    "gaia_core/cognition/deliberation.py",
    "gaia_core/cognition/sleep_task_scheduler.py",
    "gaia_core/utils/prompt_builder.py",
    "gaia_core/utils/mcp_client.py",
]


@pytest.mark.skipif(importlib.util.find_spec("pylint") is None,
                    reason="pylint not in this image (gaia-core [dev] extras since rov4)")
def test_no_unbound_locals_in_vital_organs():
    targets = [t for t in TARGETS if (ROOT / t).exists()]
    assert targets, "none of the vital organs found"
    out = subprocess.run(
        [sys.executable, "-m", "pylint", "--disable=all", f"--enable={CHECKS}",
         "--score=n", "--output-format=parseable", "--jobs=1", *targets],
        cwd=ROOT, capture_output=True, text=True, timeout=240)
    hits = [line for line in out.stdout.splitlines() if line.startswith("gaia_core")]
    assert not hits, "a variable can be read before it is set:\n" + "\n".join(hits)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
