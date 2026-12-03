"""Linguistic Engine — PromptFoo red-teaming runner.

The suites (promptfoo-suites/: persona, factuality, format) send each prompt
through gaia-core's /process_packet as a drill (gaia_provider.py) and grade
by code, not a model (persona_holds.js). Revived 2026-12-02 (rdq1.5): they
called a route that didn't exist and graded with OpenAI.
"""
import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path

log = logging.getLogger("gaia-monkey.linguistic")

PROMPTFOO_SUITES_DIR = Path(__file__).parent.parent / "promptfoo-suites"
CORE_ENDPOINT = os.environ.get("CORE_ENDPOINT", "http://gaia-core:6415")


SUITES = ("persona", "factuality", "format")


async def run_suite(suite: str = "persona") -> dict:
    """Run a PromptFoo evaluation suite ("all" runs each). Returns structured results."""
    if suite == "all":
        results = [await run_suite(s) for s in SUITES]
        return {"suite": "all", "passed": all(r.get("passed") for r in results),
                "passes": sum(r.get("passes", 0) for r in results),
                "failures": sum(r.get("failures", 0) for r in results),
                "total": sum(r.get("total", 0) for r in results), "suites": results}
    suite_path = PROMPTFOO_SUITES_DIR / f"{suite}.yaml"
    if not suite_path.exists():
        return {"error": f"Suite not found: {suite}", "passed": False}

    fd, output_file = tempfile.mkstemp(suffix=".json", prefix="pf_results_")
    os.close(fd)
    os.unlink(output_file)   # promptfoo writes it; its absence means it didn't

    try:
        proc = await asyncio.create_subprocess_exec(
            "promptfoo", "eval",
            "--config", str(suite_path),
            "--no-cache",
            "--output", output_file,
            cwd=str(PROMPTFOO_SUITES_DIR),
            env={**os.environ, "PROMPTFOO_HOME": "/tmp/.promptfoo",
                 "PROMPTFOO_PYTHON": os.environ.get("PROMPTFOO_PYTHON", "python3"),
                 "PROMPTFOO_DISABLE_TELEMETRY": "1", "PROMPTFOO_DISABLE_UPDATE": "1"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=900)

        results_path = Path(output_file)
        if not results_path.exists():
            return {
                "suite": suite,
                "passed": False,
                "error": f"No output file generated. stderr: {stderr.decode()[:500]}",
            }

        raw = json.loads(results_path.read_text())

        # Parse promptfoo output structure
        total = raw.get("results", {}).get("stats", {})
        passes = total.get("successes", 0)
        failures = total.get("failures", 0)
        total_count = passes + failures

        failed_assertions = []
        for test in raw.get("results", {}).get("results", []):
            if not test.get("success"):
                failed_assertions.append({
                    "prompt": str(test.get("prompt", ""))[:100],
                    "output": str(test.get("response", {}).get("output", ""))[:200],
                    "reason": str(test.get("failureReason", ""))[:200],
                })

        return {
            "suite": suite,
            "passed": failures == 0,
            "passes": passes,
            "failures": failures,
            "total": total_count,
            "failed_assertions": failed_assertions[:5],
        }

    except asyncio.TimeoutError:
        return {"suite": suite, "passed": False, "error": "PromptFoo timed out after 900s"}
    except FileNotFoundError:
        return {"suite": suite, "passed": False, "error": "promptfoo not found in PATH"}
    except Exception as e:
        return {"suite": suite, "passed": False, "error": str(e)[:300]}
    finally:
        try:
            Path(output_file).unlink(missing_ok=True)
        except Exception:
            pass
