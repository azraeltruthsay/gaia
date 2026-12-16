"""How gaia looks at the system: HTTP to GAIA's services, the docker command,
nvidia-smi, the disk. Standard library only, every call bounded by a timeout,
and every failure an answer ("unreachable"), never a crash: a rescue tool must
work when what it looks at is broken.

The runner and the HTTP getter can be swapped (tests do), through Probe.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# Host-side addresses; GAIA_<NAME>_URL overrides each.
ENDPOINTS = {
    "orchestrator": "http://127.0.0.1:6410",
    "doctor": "http://127.0.0.1:6419",
    "core": "http://127.0.0.1:6415",
    "prime": "http://127.0.0.1:7777",
    "mcp": "http://127.0.0.1:8765",
    "monkey": "http://127.0.0.1:6420",
    "study": "http://127.0.0.1:8766",
    "audio": "http://127.0.0.1:8080",
}


def endpoint(name: str) -> str:
    return os.environ.get(f"GAIA_{name.upper()}_URL", ENDPOINTS[name]).rstrip("/")


@dataclass
class Result:
    ok: bool
    data: object = None
    error: str = ""


def _http_get(url: str, timeout: float) -> Result:
    try:
        with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except HTTPError as e:
        return Result(False, error=f"HTTP {e.code}")
    except (URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        return Result(False, error=f"unreachable ({reason})")
    try:
        return Result(True, json.loads(body))
    except ValueError:
        return Result(True, body)


def _run(argv: List[str], timeout: float) -> Tuple[int, str, str]:
    if not shutil.which(argv[0]):
        return 127, "", f"{argv[0]} isn't installed"
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", f"{' '.join(argv[:2])} took longer than {timeout:.0f} s"
    except OSError as e:
        return 126, "", str(e)
    return p.returncode, p.stdout, p.stderr


class Probe:
    def __init__(self, http: Callable[[str, float], Result] = _http_get,
                 run: Callable[[List[str], float], Tuple[int, str, str]] = _run):
        self.http, self.run = http, run

    def get(self, service: str, path: str, timeout: float = 4.0) -> Result:
        return self.http(endpoint(service) + path, timeout)

    # ── docker ──────────────────────────────────────────────────────
    def containers(self) -> Result:
        """Every container: name, state, health, status text, restart count."""
        code, out, err = self.run(["docker", "ps", "-a", "--format", "{{json .}}"], 15)
        if code != 0:
            return Result(False, error=(err.strip() or f"docker exited {code}").splitlines()[-1])
        rows = []
        for line in out.splitlines():
            try:
                c = json.loads(line)
            except ValueError:
                continue
            status = c.get("Status", "")
            health = ("unhealthy" if "(unhealthy)" in status else "healthy" if "(healthy)" in status
                      else "starting" if "(health: starting)" in status else "")
            rows.append({"name": c.get("Names", ""), "state": c.get("State", ""), "health": health,
                         "status": status, "image": c.get("Image", "")})
        return Result(True, sorted(rows, key=lambda r: r["name"]))

    def logs(self, container: str, lines: int, since: str = "", follow: bool = False) -> List[str]:
        argv = ["docker", "logs", "--tail", str(lines)]
        if since:
            argv += ["--since", since]
        if follow:
            argv.append("-f")
        return argv + [container]

    # ── GPU and disks ───────────────────────────────────────────────
    def gpu(self) -> Result:
        code, out, err = self.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                                   "--format=csv,noheader,nounits"], 10)
        if code != 0:
            return Result(False, error=(err.strip() or f"nvidia-smi exited {code}").splitlines()[-1])
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                try:
                    gpus.append({"name": parts[0], "used_mb": int(parts[1]), "total_mb": int(parts[2]),
                                 "util_pct": int(parts[3])})
                except ValueError:
                    continue
        return Result(True, gpus)

    @staticmethod
    def disk(path: str) -> Optional[dict]:
        try:
            u = shutil.disk_usage(path)
        except OSError:
            return None
        return {"path": path, "total_gb": u.total / 1e9, "free_gb": u.free / 1e9}
