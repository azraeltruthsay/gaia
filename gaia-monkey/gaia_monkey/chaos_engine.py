"""Chaos Engine — container-level drills and the code (mutation) drill.

Drills touch candidates only (hktt.7, security audit S16): a target that isn't
a "*-candidate" container is refused unless the operator sets
MONKEY_ALLOW_PRODUCTION_DRILLS=1 in the monkey's environment, a deliberate
compose change no HTTP call can make.
"""
import ast
import io
import logging
import os
import re
import subprocess
import tarfile
import time
from pathlib import Path
from urllib.request import urlopen, Request

from gaia_monkey import cognitive_validator, fault_injector, meditation_controller, serenity_manager

log = logging.getLogger("gaia-monkey.chaos")

GAIA_PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/gaia/GAIA_Project"))
CORE_ENDPOINT = os.environ.get("CORE_ENDPOINT", "http://gaia-core:6415")
DOCTOR_ENDPOINT = os.environ.get("DOCTOR_ENDPOINT", "http://gaia-doctor:6419")

SERVICES = {
    "gaia-core": ("http://gaia-core:6415/health", "restart"),
    "gaia-web": ("http://gaia-web:6414/health", "restart"),
    "gaia-mcp": ("http://gaia-mcp:8765/health", "restart"),
    "gaia-prime": ("http://gaia-prime:7777/health", None),
    "gaia-audio": ("http://gaia-audio:8080/health", None),
    "gaia-core-candidate": ("http://gaia-core-candidate:6415/health", "ha"),
    "gaia-mcp-candidate": ("http://gaia-mcp-candidate:8765/health", "ha"),
}


def production_drills_allowed() -> bool:
    return os.environ.get("MONKEY_ALLOW_PRODUCTION_DRILLS", "0") == "1"


def target_problem(name) -> str | None:
    """Why `name` can't be drilled, or None."""
    if not isinstance(name, str) or name not in SERVICES:
        return "not in registry"
    if not name.endswith("-candidate") and not production_drills_allowed():
        return "production target refused (drills are candidate-only; MONKEY_ALLOW_PRODUCTION_DRILLS=1 allows)"
    return None


def check_health(name: str, url: str) -> bool:
    try:
        req = Request(url, method="GET")
        with urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def run_container_drill(targets: list[str] | None = None) -> dict:
    """Container-level fault injection drill. Requires active Defensive Meditation."""
    if not meditation_controller.is_active():
        return {"error": "Chaos drill requires active Defensive Meditation"}

    drill_targets = targets or ["gaia-core-candidate", "gaia-mcp-candidate"]
    results = []

    for name in drill_targets:
        problem = target_problem(name)
        if problem:
            results.append({"service": name, "status": "skipped", "reason": problem})
            continue

        url = SERVICES[name][0]
        entry = {"service": name}

        if not check_health(name, url):
            entry["status"] = "skipped"
            entry["reason"] = "already unhealthy at drill start"
            results.append(entry)
            continue

        log.info("🐒 Chaos drill: stopping %s...", name)
        entry["baseline"] = "healthy"

        try:
            stop_result = subprocess.run(["docker", "stop", name], capture_output=True, text=True, timeout=30)
            if stop_result.returncode != 0:
                entry["status"] = "failed"
                entry["reason"] = f"docker stop failed: {stop_result.stderr.strip()[:200]}"
                results.append(entry)
                continue
        except subprocess.TimeoutExpired:
            entry["status"] = "failed"
            entry["reason"] = "docker stop timed out"
            results.append(entry)
            continue

        time.sleep(2)
        if check_health(name, url):
            entry["status"] = "anomaly"
            entry["reason"] = "still healthy after stop"
            results.append(entry)
            continue

        log.info("🐒 Chaos drill: %s confirmed DOWN — restarting...", name)
        entry["fault_injected"] = True

        try:
            start_result = subprocess.run(["docker", "start", name], capture_output=True, text=True, timeout=30)
            if start_result.returncode != 0:
                entry["status"] = "failed"
                entry["reason"] = f"docker start failed: {start_result.stderr.strip()[:200]}"
                results.append(entry)
                continue
        except subprocess.TimeoutExpired:
            entry["status"] = "failed"
            entry["reason"] = "docker start timed out"
            results.append(entry)
            continue

        recovered = False
        for _ in range(6):
            time.sleep(5)
            if check_health(name, url):
                recovered = True
                break

        if recovered:
            serenity_manager.record_recovery("service_recovery", f"chaos-drill: {name}", meditation_controller.is_active())
            log.info("🐒 Chaos drill: %s RECOVERED ✓", name)
            entry["status"] = "recovered"

            if "core" in name:
                core_endpoint = SERVICES[name][0].rsplit("/health", 1)[0]
                log.info("🐒 Running cognitive validation against %s...", name)
                cog_result = cognitive_validator.validate(
                    core_endpoint, max_s=float(os.environ.get("SERENITY_CANDIDATE_PROBE_MAX_S", "180")))
                entry["cognitive_validation"] = cog_result
                if cog_result["passed"]:
                    serenity_manager.record_recovery("cognitive_validation", f"chaos-drill inference: {name}", meditation_controller.is_active())
                    log.info("🐒 Cognitive validation PASSED for %s (%.0fms)", name, cog_result["latency_ms"])
                else:
                    log.warning("🐒 Cognitive validation FAILED for %s: %s", name,
                                "; ".join(cog_result.get("reasons") or []) or cog_result.get("error"))
        else:
            log.error("🐒 Chaos drill: %s FAILED TO RECOVER after 30s", name)
            entry["status"] = "failed_recovery"

        results.append(entry)

    return {
        "drill_results": results,
        "serenity": serenity_manager.get_report(),
        "meditation_active": meditation_controller.is_active(),
    }


# ---------------------------------------------------------------------------
# Code drill (hktt.4): a mutation drill on a throwaway copy
# ---------------------------------------------------------------------------
# It used to write the fault into the running candidate with `docker exec`
# (always refused: the candidate's /app is read-only) and, had it worked,
# into the host's candidates/ source through the bind mount. Now the service's
# source is streamed as a tar into `docker run --rm --network none` of the
# candidate's own image, the fault is applied to that copy only, and the tests
# that import the mutated module run there. Nothing on disk or in a running
# container changes. The question it answers: do her tests catch the fault?
# "caught" (tests fail) is the good outcome; "missed" is a test gap; "no_tests"
# means no test imports the module. No Serenity credit: it drills the tests,
# not her recovery.

CODE_DRILL_TIMEOUT = int(os.environ.get("CODE_DRILL_TIMEOUT", "600"))
_SKIP_DIRS = {"__pycache__", ".pytest_cache", "data", "logs", "shared", "node_modules", ".git"}
_KEEP_FILES = re.compile(r"(\.py|pytest\.ini|pyproject\.toml|setup\.cfg|conftest\.py)$")
_TAR_CAP = 60 * 1024 * 1024


def _add_tree(tar: tarfile.TarFile, root: Path, arc_root: str, replace: dict) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            p = Path(dirpath) / fn
            if not _KEEP_FILES.search(fn):
                continue
            arc = f"{arc_root}/{p.relative_to(root)}"
            data = replace[p].encode() if p in replace else p.read_bytes()
            total += len(data)
            if total > _TAR_CAP:
                raise ValueError(f"source copy over {_TAR_CAP // (1024 * 1024)} MB")
            info = tarfile.TarInfo(arc)
            info.size, info.mode, info.mtime = len(data), 0o644, int(time.time())
            tar.addfile(info, io.BytesIO(data))
    return total


def build_copy(service_dir: Path, common_dir: Path | None, target: Path, broken: str) -> bytes:
    """A tar of the service (svc/) and gaia-common (gc/) with `target` replaced."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        _add_tree(tar, service_dir, "svc", {target: broken})
        if common_dir and common_dir.exists():
            _add_tree(tar, common_dir, "gc", {})
    return buf.getvalue()


def tests_for(service_dir: Path, target: Path) -> list[str]:
    """Test files (relative to the service dir) that import the mutated module."""
    try:
        mod = ".".join(target.relative_to(service_dir).with_suffix("").parts)
    except ValueError:
        return []
    pat = re.compile(rf"(?:from|import)\s+{re.escape(mod)}\b")
    found = []
    for t in sorted(service_dir.rglob("test_*.py")):
        if any(part in _SKIP_DIRS for part in t.parts):
            continue
        try:
            if pat.search(t.read_text(errors="replace")):
                found.append(str(t.relative_to(service_dir)))
        except OSError:
            continue
    return found


def container_image(name: str) -> str | None:
    r = subprocess.run(["docker", "inspect", "--format", "{{.Config.Image}}", name],
                       capture_output=True, text=True, timeout=15)
    return r.stdout.strip() or None if r.returncode == 0 else None


def throwaway_cmd(image: str, tests: list[str]) -> list[str]:
    """The docker command: no network, no mounts, removed on exit."""
    script = ("mkdir -p /tmp/w && cd /tmp/w && tar -x && cd svc && "
              "PYTHONPATH=/tmp/w/svc:/tmp/w/gc PYTHONDONTWRITEBYTECODE=1 "
              "python -m pytest -q -x -p no:cacheprovider " + " ".join(tests))
    return ["docker", "run", "--rm", "-i", "--network", "none", "--memory", "2g",
            "--cpus", "2", "--user", "0", "--entrypoint", "sh", image, "-c", script]


def run_code_drill(targets: list[str] | None = None, difficulty: int | None = None) -> dict:
    """Inject a semantic fault into a throwaway copy and see if the tests catch it."""
    if difficulty is None:
        difficulty = fault_injector.get_difficulty_for_serenity(serenity_manager.get_report().get("score", 0.0))

    results = []
    for name in targets or ["gaia-core-candidate"]:
        problem = target_problem(name)
        if problem or name not in fault_injector.SERVICE_CODE_DIRS:
            results.append({"service": name, "status": "skipped", "reason": problem or "no source dir"})
            continue
        entry = {"service": name, "type": "mutation_on_copy", "difficulty": difficulty}
        service_dir = fault_injector.SERVICE_CODE_DIRS[name]
        target = None
        for _ in range(10):   # a source module, not a test
            pick = fault_injector.pick_target_file(name)
            if pick and "tests" not in pick.relative_to(service_dir).parts and not pick.name.startswith("test_"):
                target = pick
                break
        if not target:
            results.append({**entry, "status": "skipped", "reason": "no suitable target file found"})
            continue
        entry["target_file"] = str(target.relative_to(GAIA_PROJECT_ROOT))
        original = target.read_text()
        broken, desc = fault_injector.inject_semantic_fault(original, difficulty=difficulty)
        try:
            ast.parse(broken)
        except SyntaxError:
            broken, desc = ("_chaos_undef = _nonexistent_var_12345  # CHAOS_MONKEY_INJECT\n" + original,
                            "injected NameError (fallback)")
        entry["fault_description"] = desc
        tests = tests_for(service_dir, target)
        entry["tests"] = tests[:20]
        if not tests:
            results.append({**entry, "status": "no_tests"})
            continue
        image = container_image(name)
        if not image:
            results.append({**entry, "status": "skipped", "reason": "candidate image not found"})
            continue
        common = GAIA_PROJECT_ROOT / "candidates" / "gaia-common"
        try:
            # The same tests on the unmutated copy first: a failure there is
            # the environment's, and the drill can't say anything.
            base = subprocess.run(throwaway_cmd(image, tests[:20]), input=build_copy(service_dir, common, target, original),
                                  capture_output=True, timeout=CODE_DRILL_TIMEOUT)
            if base.returncode != 0:
                results.append({**entry, "status": "error",
                                "reason": f"tests fail without the fault (exit {base.returncode})"})
                continue
            r = subprocess.run(throwaway_cmd(image, tests[:20]), input=build_copy(service_dir, common, target, broken),
                               capture_output=True, timeout=CODE_DRILL_TIMEOUT)
        except subprocess.TimeoutExpired:
            results.append({**entry, "status": "failed", "reason": "throwaway run timed out"})
            continue
        except (OSError, ValueError) as e:
            results.append({**entry, "status": "failed", "reason": str(e)[:200]})
            continue
        tail = (r.stdout or b"").decode(errors="replace").strip().splitlines()[-3:]
        entry["pytest_tail"] = tail
        # pytest: 0 all passed (missed); 1 failed or 2 collection error (caught,
        # since the same tests passed without the fault); else it couldn't run
        entry["status"] = {0: "missed", 1: "caught", 2: "caught"}.get(r.returncode, "error")
        if entry["status"] == "error":
            entry["reason"] = f"pytest exit {r.returncode}: " + (r.stderr or b"").decode(errors="replace")[-200:]
        log.info("🐒 Code drill %s: %s in %s (%s)", entry["status"], desc, entry["target_file"], name)
        results.append(entry)

    return {"drill_type": "code", "difficulty": difficulty, "drill_results": results,
            "serenity": serenity_manager.get_report()}
