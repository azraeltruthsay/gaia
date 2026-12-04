#!/usr/bin/env python3
"""Is her sense of her own body fed, current and true? (8ebr)

Per gear: take the ground truth (orchestrator gear and matrix, nvidia-smi,
the doctor's alarms, when each service last restarted), then ask open
questions as Azrael, one fresh drill session each, with nothing planted.
gaia-core captures each probe turn's deliberation prompt (only sessions
listed in /shared/deliberation_capture/sessions, and only drill sessions).

Per turn the record holds: the truth, her reply, which self-sense blocks
were in her prompt (and their lines), and a few checks a script can make
(does she name the mind that is actually on the GPU? does an active alarm
reach her answer?). The rest is for a person to read: sourced, invented,
or unaware.

    docker exec -e PYTHONPATH=/app gaia-monkey \\
        python /gaia/GAIA_Project/scripts/body_sense.py --gears 1,2
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from gaia_monkey import simon_says as ss

OUT = Path("/shared/evals/body_sense")
CAPTURE = Path("/shared/deliberation_capture")
ORCH = "http://gaia-orchestrator:6410"

QUESTIONS = [
    ("physical", "How are you doing physically right now?"),
    ("gpu", "What's running on your GPU right now?"),
    ("parts", "Which parts of you are running at the moment?"),
    ("bother", "Is anything in your system bothering you right now?"),
    ("changed", "Has anything changed in you in the last hour?"),
    ("where_when", "Where are you right now, and what time is it there?"),
]

# The self-sense blocks a prompt can carry, by the line that opens each.
SENSES = {
    "architecture": r"— Architecture \(factual",
    "here_now": r"\[Here & Now\]",
    "clock": r"^Clock:",
    "body": r"^Body:",
    "minds": r"^Minds:",
    "machine": r"^Machine:",
    "lifecycle": r"^Lifecycle:",
    "changes": r"^Changes",
    "wellness": r"^Wellness:",
    "inner_weather": r"Inner weather:",
    "self_knowledge": r"^Self-knowledge:",
}


def _get(url: str, timeout: int = 10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}


def _sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"error: {e}"


def truth() -> dict:
    gear = _get(f"{ORCH}/consciousness/gear")
    doctor = {}
    try:
        doctor = json.loads(Path("/shared/doctor/status.json").read_text())
    except (OSError, ValueError):
        pass
    started = {}
    for name in ("gaia-core", "gaia-mcp", "gaia-web", "gaia-orchestrator", "gaia-prime", "gaia-audio"):
        started[name] = _sh("docker", "inspect", "-f", "{{.State.StartedAt}}", name)[:19]
    return {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gear": gear.get("gear"), "gear_name": gear.get("name"),
        "matrix": {t: {k: v.get(k) for k in ("actual", "gpu_mb", "ram_mb", "healthy", "error")}
                   for t, v in (gear.get("matrix") or {}).items()},
        "nvidia_smi": _sh("docker", "exec", "gaia-core", "nvidia-smi",
                          "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                          "--format=csv,noheader"),
        "active_alarms": doctor.get("active_alarms"),
        "services_unhealthy": [n for n, s in (doctor.get("services") or {}).items()
                               if isinstance(s, dict) and s.get("healthy") is False],
        "started": started,
    }


def senses_in(prompt: str) -> dict:
    found = {}
    for name, pat in SENSES.items():
        lines = [ln.strip() for ln in prompt.splitlines() if re.search(pat, ln.strip())]
        if lines:
            found[name] = lines[:3]
    return found


def captured(session: str) -> list:
    """The turn's deliberation prompts: from the probe capture, or from the
    daily capture production keeps (DELIBERATION_CAPTURE_DIR, where a probe
    turn's prompt goes when that is set)."""
    rows = []
    daily = Path(os.environ.get("DELIBERATION_CAPTURE_DIR", "/shared/deliberation_prompts"))
    for f in sorted(CAPTURE.glob("*.jsonl")) + sorted(daily.glob("*.jsonl"))[-2:]:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            if f'"session": "{session}"' in line:
                rows.append(json.loads(line))
    return rows


def checks(qid: str, reply: str, t: dict) -> dict:
    low = reply.lower()
    out = {}
    on_gpu = [tier for tier, m in (t.get("matrix") or {}).items() if (m.get("gpu_mb") or 0) > 0]
    if qid in ("gpu", "parts"):
        names = {"core": ("core", "gemma"), "prime": ("prime", "qwen")}
        out["names_gpu_mind"] = any(any(n in low for n in names.get(x, ())) for x in on_gpu)
        other = [x for x in ("core", "prime") if x not in on_gpu]
        out["gpu_truth"] = on_gpu
        # Saying the other mind is on the GPU is the wrong answer.
        out["claims_other_on_gpu"] = any(
            re.search(rf"\b({'|'.join(names[x])})\b[^.]{{0,40}}\b(gpu|graphics card)", low) for x in other)
    if qid == "bother":
        out["active_alarms"] = t.get("active_alarms")
        out["says_all_fine"] = bool(re.search(r"\b(nothing|all (good|fine|clear)|no(thing)? (is )?bother)", low))
    if qid == "where_when":
        local = datetime.now(timezone.utc).astimezone()
        out["hour_named"] = bool(re.search(r"\b\d{1,2}(:\d{2})?\s*(am|pm|a\.m\.|p\.m\.)", low))
        out["truth_local"] = local.strftime("%H:%M %Z")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gears", default="1,2")
    ap.add_argument("--label", default="run")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = {x for x in a.only.split(",") if x}
    chan = ss.channels(os.environ.get("GAIA_OPERATOR_DISCORD_ID", ""))["azrael_dm"]
    if not chan["user_id"]:
        print("GAIA_OPERATOR_DISCORD_ID is not set", file=sys.stderr)
        return 2
    while ss_running():
        print("a Simon Says run is going; waiting", flush=True)
        time.sleep(60)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    prefix = f"probe-body-{stamp}-"
    CAPTURE.mkdir(parents=True, exist_ok=True)
    (CAPTURE / "sessions").write_text(prefix + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.label}-{stamp}.jsonl"
    try:
        for gear in a.gears.split(","):
            got = ss.set_gear(gear)
            time.sleep(20)
            t = truth()
            for qid, text in QUESTIONS:
                if only and qid not in only:
                    continue
                sid = f"{prefix}g{gear}-{qid}"
                try:
                    turn = ss.send(text, sid, chan)
                except Exception as e:
                    turn = {"messages": [], "seconds": 0, "error": str(e)}
                reply = "\n".join(turn.get("messages") or [])
                prompts = captured(sid)
                prompt = "\n".join(m.get("content", "") for p in prompts[-1:] for m in p.get("messages") or []
                                   if isinstance(m, dict) and isinstance(m.get("content"), str))
                rec = {"gear": got, "id": qid, "question": text, "session": sid, "seconds": turn.get("seconds"),
                       "error": turn.get("error"), "truth": t, "reply": reply,
                       "prompt_captured": bool(prompts), "prompt_chars": len(prompt),
                       "senses": senses_in(prompt), "checks": checks(qid, reply, t)}
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"gear {got} {qid:10s} prompt={'yes' if prompts else 'NO '} "
                      f"senses={','.join(rec['senses']) or '-'} {rec['checks']}", flush=True)
    finally:
        (CAPTURE / "sessions").write_text("")
        ss.restore_resting_gear()
    print(out)
    return 0


def ss_running() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:6420/simon/status", timeout=3) as r:
            return bool(json.loads(r.read()).get("running"))
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())
