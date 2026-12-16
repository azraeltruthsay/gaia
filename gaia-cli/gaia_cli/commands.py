"""The commands: what they show and how. Read-only, all of them, for now
(GAIA_Project-k4vi step 1); a command that changes live state will say what it
will do and ask first."""
from __future__ import annotations

import os
from typing import List, Optional

from . import __version__
from .out import emit_json, heading, local_time, mark, paint, table
from .registry import Arg, command, topic

# lifecycle state -> the gear she calls it
GEARS = {"parked": "P", "awake": "1", "listening": "1+", "focusing": "2", "sleep": "S",
         "sleeping": "S", "deep_sleep": "0", "meditation": "T", "off": "off"}
LEVELS = {"conscious": "on the GPU", "subconscious": "on the CPU", "unconscious": "unloaded"}
DISKS = ("/gaia", "/mnt/dockerdata")
LOW_DISK_GB = 10


def gear_label(state: str) -> str:
    g = GEARS.get((state or "").lower())
    return f"gear {g} ({state})" if g else (state or "unknown")


# ── collecting ─────────────────────────────────────────────────────────

def collect(ctx) -> dict:
    """Everything `status` shows, each part on its own: one that can't be read
    is reported as such and the rest still come."""
    p = ctx.probe
    out = {}
    c = p.containers()
    out["containers"] = gaia_only(c.data) if c.ok else {"error": c.error}
    life = p.get("orchestrator", "/lifecycle/state")
    out["lifecycle"] = life.data if life.ok else {"error": life.error}
    matrix = p.get("orchestrator", "/consciousness/matrix")
    out["matrix"] = matrix.data if matrix.ok else {"error": matrix.error}
    gpu = p.gpu()
    out["gpu"] = gpu.data if gpu.ok else {"error": gpu.error}
    alarms = p.get("doctor", "/alarms")
    out["alarms"] = alarms.data if alarms.ok else {"error": alarms.error}
    out["disks"] = [d for d in (p.disk(x) for x in DISKS) if d]
    return out


def gaia_only(rows):
    """GAIA's containers, not ELK, dozzle or a one-off `docker run`."""
    return [r for r in rows if r["name"].startswith("gaia")]


def _err(part) -> Optional[str]:
    return part.get("error") if isinstance(part, dict) and "error" in part else None


def container_summary(rows) -> dict:
    running = [r for r in rows if r["state"] == "running"]
    return {
        "running": len(running),
        "unhealthy": [r["name"] for r in rows if r["health"] == "unhealthy"],
        "restarting": [r["name"] for r in rows if r["state"] == "restarting"],
        "stopped": [r["name"] for r in rows if r["state"] in ("exited", "dead", "created")],
    }


# ── status ─────────────────────────────────────────────────────────────

@command("status", summary="How GAIA is: services, gear, GPU, alarms and disks",
         description="""
One screen on GAIA's state. Each part is read on its own: if the orchestrator
or the doctor is down, the rest is still shown, and that part says it couldn't
be reached.

Services come from Docker; the gear and her two minds from the orchestrator;
the GPU from nvidia-smi; alarms from the doctor; free space from the disks.
""",
         examples=[("gaia status", "the overview"), ("gaia --json status", "the same, as JSON for scripts")],
         see_also=["gaia-gear", "gaia-rescue", "gaia-alarms"])
def status(args, ctx) -> int:
    s = collect(ctx)
    if ctx.json:
        emit_json(s)
        return 0
    rows = []
    c = s["containers"]
    if _err(c):
        rows.append(["Services", mark(False) + " " + _err(c)])
    else:
        sm = container_summary(c)
        bad = sm["unhealthy"] + sm["restarting"]
        text = f"{sm['running']} running"
        if sm["unhealthy"]:
            text += ", " + paint(f"unhealthy: {', '.join(sm['unhealthy'])}", "red")
        if sm["restarting"]:
            text += ", " + paint(f"restarting: {', '.join(sm['restarting'])}", "red")
        if sm["stopped"]:
            text += ", " + paint(f"stopped: {', '.join(sm['stopped'])}", "dim")
        rows.append(["Services", mark(not bad) + " " + text])
    rows.append(["Gear", _gear_line(s["lifecycle"], s["matrix"])])
    rows.append(["GPU", _gpu_line(s["gpu"])])
    rows.append(["Alarms", _alarm_line(s["alarms"])])
    rows.append(["Disks", _disk_line(s["disks"])])
    print(heading("GAIA"))
    print(table(rows))
    alarms = s["alarms"].get("alarms") if isinstance(s["alarms"], dict) else None
    for a in alarms or []:
        print(f"    {paint(a.get('service', '?'), 'yellow')}: {a.get('reason', '')}"
              + paint(f"  ({local_time(a.get('time', ''))})", "dim"))
    return 0


def _gear_line(life, matrix) -> str:
    if _err(life):
        return mark(False) + " orchestrator " + _err(life)
    line = gear_label(life.get("state", ""))
    if isinstance(matrix, dict) and not _err(matrix):
        minds = []
        for name in ("core", "prime"):
            t = matrix.get(name) or {}
            where = LEVELS.get(t.get("actual", ""), t.get("actual", "?"))
            extra = ""
            if t.get("transitioning"):
                extra = paint(f" → {LEVELS.get(t.get('target', ''), t.get('target', ''))}", "yellow")
            if t.get("error"):
                extra += paint(f" ({t['error']})", "red")
            minds.append(f"{name.capitalize()} {where}{extra}")
        line += " · " + " · ".join(minds)
    return line


def _gpu_line(gpu) -> str:
    if _err(gpu):
        return mark(None) + " " + _err(gpu)
    if not gpu:
        return mark(None) + " no GPU seen"
    g = gpu[0]
    return f"{g['name']} · {g['used_mb'] / 1024:.1f} of {g['total_mb'] / 1024:.1f} GB · {g['util_pct']}% busy"


def _alarm_line(alarms) -> str:
    if _err(alarms):
        return mark(None) + " doctor " + _err(alarms)
    n = len(alarms.get("alarms") or [])
    return mark(n == 0) + (" none" if n == 0 else f" {n}")


def _disk_line(disks) -> str:
    if not disks:
        return mark(None) + " no GAIA drive mounted here"
    parts = []
    for d in disks:
        low = d["free_gb"] < LOW_DISK_GB
        text = f"{d['path']} {d['free_gb']:.0f} GB free"
        parts.append(paint(text, "red") if low else text)
    return " · ".join(parts)


# ── gear ───────────────────────────────────────────────────────────────

@command("gear", summary="Which gear she is in, and where each mind is",
         description="""
Her gear (see gaia-gears(7)) and, for Core and Prime, where each one is
(GPU, CPU or unloaded), where the orchestrator wants it, and any error it
reported. Read from the orchestrator.
""",
         examples=[("gaia gear", "the gear and both minds")],
         see_also=["gaia-gears", "gaia-status"])
def gear(args, ctx) -> int:
    life = ctx.probe.get("orchestrator", "/lifecycle/state")
    matrix = ctx.probe.get("orchestrator", "/consciousness/matrix")
    if ctx.json:
        emit_json({"lifecycle": life.data if life.ok else {"error": life.error},
                   "matrix": matrix.data if matrix.ok else {"error": matrix.error}})
        return 0 if life.ok else 1
    if not life.ok:
        print(mark(False) + f" the orchestrator is {life.error}. Try: gaia rescue")
        return 1
    print(heading(gear_label(life.data.get("state", ""))))
    rows = [["", "where", "wanted", "model", ""]]
    tiers = life.data.get("tiers") or {}
    m = matrix.data if matrix.ok and isinstance(matrix.data, dict) else {}
    for name in ("core", "prime"):
        t, mt = tiers.get(name) or {}, m.get(name) or {}
        model = os.path.basename(t.get("model_path") or "") or "-"
        where = LEVELS.get(mt.get("actual", ""), t.get("device", "?"))
        wanted = LEVELS.get(mt.get("target", ""), "-")
        note = paint(mt["error"], "red") if mt.get("error") else (paint("moving", "yellow") if mt.get("transitioning") else "")
        rows.append([name.capitalize(), where, wanted, model, note])
    print(table(rows))
    return 0


# ── gpu ────────────────────────────────────────────────────────────────

@command("gpu", summary="What the GPU holds and who owns it",
         description="""
GPU memory and load from nvidia-smi, and from the doctor who holds the GPU
lease and who is waiting for it. On WSL, nvidia-smi's figure includes what
Windows and its apps hold.
""",
         examples=[("gaia gpu", "memory, load and the lease")], see_also=["gaia-gear"])
def gpu(args, ctx) -> int:
    g = ctx.probe.gpu()
    lease = ctx.probe.get("doctor", "/gpu")
    if ctx.json:
        emit_json({"gpu": g.data if g.ok else {"error": g.error},
                   "lease": lease.data if lease.ok else {"error": lease.error}})
        return 0
    rows = [["Card", _gpu_line(g.data if g.ok else {"error": g.error})]]
    if lease.ok and isinstance(lease.data, dict):
        owner = lease.data.get("owner") or "none"
        queue = lease.data.get("queue") or []
        rows.append(["Lease", f"{owner}" + (f" · waiting: {', '.join(map(str, queue))}" if queue else "")])
    else:
        rows.append(["Lease", mark(None) + " doctor " + lease.error])
    print(heading("GPU"))
    print(table(rows))
    return 0


# ── alarms ─────────────────────────────────────────────────────────────

@command("alarms", summary="The doctor's active alarms",
         description="""
Every alarm the doctor has raised and not yet cleared: which service, why,
and when (in your timezone).
""",
         examples=[("gaia alarms", "list them")], see_also=["gaia-status"])
def alarms(args, ctx) -> int:
    r = ctx.probe.get("doctor", "/alarms")
    if ctx.json:
        emit_json(r.data if r.ok else {"error": r.error})
        return 0 if r.ok else 1
    if not r.ok:
        print(mark(False) + f" the doctor is {r.error}. Try: gaia rescue")
        return 1
    items = r.data.get("alarms") or []
    if not items:
        print(mark(True) + " no alarms")
        return 0
    for a in items:
        print(f"{paint(a.get('service', '?'), 'yellow')}  {local_time(a.get('time', ''))}\n    {a.get('reason', '')}")
    return 0


# ── services and logs ──────────────────────────────────────────────────

@command("services", summary="Every container: running, healthy, how long",
         description="""
GAIA's containers as Docker sees them, unhealthy and stopped ones first.
Needs only Docker.
""",
         args=[Arg("--all", "include containers that aren't GAIA's (ELK, dozzle, one-off runs)", flag=True, short="-a")],
         examples=[("gaia services", "GAIA's containers"), ("gaia services -a", "every container")],
         see_also=["gaia-logs", "gaia-rescue"], rescue=True)
def services(args, ctx) -> int:
    r = ctx.probe.containers()
    if not r.ok:
        print(mark(False) + " " + r.error)
        return 1
    rows = r.data if args.all else gaia_only(r.data)
    if ctx.json:
        emit_json(rows)
        return 0

    def rank(c):
        return (c["health"] != "unhealthy", c["state"] == "running", c["name"])
    out = []
    for c in sorted(rows, key=rank):
        ok = None if c["state"] != "running" else c["health"] != "unhealthy"
        out.append([mark(ok), c["name"], c["status"]])
    print(table(out, indent=0))
    return 0


def service_names(ctx) -> List[str]:
    r = ctx.probe.containers()
    return [c["name"] for c in r.data] if r.ok else []


@command("logs", summary="A service's recent log lines",
         description="""
The last lines a container wrote (docker logs). The service is a container
name; `gaia-` may be left off (`gaia logs core`). Docker's own timestamps are
UTC.
""",
         args=[Arg("service", "the container, e.g. core or gaia-core", complete="services"),
               Arg("--lines", "how many lines from the end", metavar="N", default=50, short="-n", type=int),
               Arg("--since", "only lines since then: 10m, 2h, or a time", metavar="WHEN", default=""),
               Arg("--follow", "keep printing new lines until Ctrl-C", flag=True, short="-f")],
         examples=[("gaia logs core", "gaia-core's last 50 lines"),
                   ("gaia logs prime -n 200 --since 30m", "Prime, the last half hour"),
                   ("gaia logs doctor -f", "follow the doctor")],
         see_also=["gaia-services"], rescue=True)
def logs(args, ctx) -> int:
    names = service_names(ctx)
    name = args.service
    if name not in names and f"gaia-{name}" in names:
        name = f"gaia-{name}"
    if names and name not in names:
        close = [n for n in names if args.service in n]
        print(f"no container called {args.service}" + (f"; did you mean {', '.join(close)}?" if close else ""))
        return 1
    argv = ctx.probe.logs(name, args.lines, args.since, args.follow)
    return ctx.exec(argv)


# ── rescue ─────────────────────────────────────────────────────────────

@command("rescue", summary="Find what's wrong using only Docker and the disks",
         description="""
For when GAIA is down or won't answer. It needs nothing of hers to be running:
only the docker command and the disks. It checks that Docker answers, that her
containers run and are healthy, that none is stuck restarting, and that the
drives have room, and for each problem says what to look at next.

It changes nothing.
""",
         examples=[("gaia rescue", "check and suggest")],
         see_also=["gaia-services", "gaia-logs", "gaia-status"], rescue=True)
def rescue(args, ctx) -> int:
    problems = diagnose(ctx)
    if ctx.json:
        emit_json(problems)
        return 1 if problems else 0
    if not problems:
        print(mark(True) + " Docker answers, every GAIA container runs and is healthy, and the drives have room.")
        print("  If she still won't answer, try: gaia status")
        return 0
    for pr in problems:
        print(mark(False) + " " + pr["what"])
        for step in pr["next"]:
            print("    " + paint("→", "cyan") + " " + step)
    return 1


def diagnose(ctx) -> List[dict]:
    out = []
    r = ctx.probe.containers()
    if not r.ok:
        out.append({"what": f"Docker doesn't answer: {r.error}",
                    "next": ["is the Docker service running? systemctl status docker",
                             "on WSL, is the Docker drive mounted? ls /mnt/dockerdata"]})
        return out
    mine = gaia_only(r.data)
    if not mine:
        out.append({"what": "there are no GAIA containers",
                    "next": ["were they removed (compose down)? See gaia help rescue"]})
    sm = container_summary(mine)
    for n in sm["restarting"]:
        out.append({"what": f"{n} keeps restarting", "next": [f"gaia logs {n} -n 100"]})
    for n in sm["unhealthy"]:
        out.append({"what": f"{n} runs but fails its health check", "next": [f"gaia logs {n} -n 100"]})
    for n in sm["stopped"]:
        if n.endswith("-candidate") and "prime" in n:
            continue   # a stopped GPU tenant is its healthy state
        out.append({"what": f"{n} is stopped", "next": [f"gaia logs {n} -n 50", f"docker start {n}"]})
    for d in (ctx.probe.disk(x) for x in DISKS):
        if d and d["free_gb"] < LOW_DISK_GB:
            out.append({"what": f"{d['path']} has only {d['free_gb']:.1f} GB free",
                        "next": ["docker system df", "see gaia help rescue"]})
    return out


# ── about gaia itself ──────────────────────────────────────────────────

@command("version", summary="gaia's own version", description="Print the version of this command.",
         examples=[("gaia version", "e.g. gaia 0.1.0")], rescue=True)
def version(args, ctx) -> int:
    print(f"gaia {__version__}")
    return 0


# ── help topics ────────────────────────────────────────────────────────

topic("gears", "GAIA's gears: which mind is on the GPU", """
GAIA's two minds share one GPU, so she runs in gears, like a transmission:

  P   parked      Core on the CPU, Prime unloaded
  1   awake       Core on the GPU, Prime on the CPU
  1+  listening   as 1, with speech recognition on the GPU
  2   focusing    Prime on the GPU, Core on the CPU (her resting gear)
  S   sleep       Core on the CPU, Prime unloaded; sleep tasks run
  0   deep sleep  both unloaded
  T   meditation  both unloaded; training owns the GPU

The orchestrator moves between them, carrying her context across each shift
(the clutch). `gaia gear` shows where she is.
""")

topic("rescue", "When GAIA is down: where to start", """
Start with `gaia rescue`. It needs only Docker and the disks, and says what
it finds and what to look at next.

Docker doesn't answer: start it (systemctl start docker). On WSL, check the
Docker drive is mounted (ls /mnt/dockerdata).

A container keeps restarting or is unhealthy: read its log (gaia logs NAME)
before anything else; the doctor restarts services itself, so a restart
loop usually means the code or its config is broken, not the container.

The containers are gone: they were removed (docker compose down), not
stopped. Bring the stack back up from the repo with the production compose
files. GAIA's data lives on the drives, not in the containers.

A drive is full: docker system df shows what Docker holds; build cache and
old images are the usual room to win back.

Only one system may run Docker on the shared Docker drive at a time (Arch or
GAIA-OS, never both).
""")

topic("safety", "What gaia will and won't do", """
Every gaia command but chat only looks. Commands that change live state (a
gear shift, a restart, a rollback) will say what they are about to do and ask
before doing it, and the ones GAIA's authority tiers guard will still need
the operator's code.

In a conversation she decides what to do, as she does on the dashboard or in
Discord. Asking her for something doesn't make it allowed: the actions her
authority tiers guard need the operator's code whoever asks, and who is asking
comes from the gaia key, never from what a message says (see gaia help
identity).

gaia never prints secrets, and never reads the TOTP secret.
""")
topic("identity", "How she knows it's you", """
She never takes a message's word for who wrote it. In the terminal, who you
are comes from the gaia key: ~/.gaia/secrets/gaia_cli_key on the host,
readable only by the operator's user, and the same key as a Docker secret
mounted in gaia-core alone.

gaia signs each message with the key: the time, the conversation and the
message itself, so a signature can't be moved to another message or sent
again, and it is good for five minutes. The key itself never leaves your
machine's disk. gaia-core checks the signature; only then does she hear the
message as the operator's. Any other terminal message is from someone, and
she treats it that way.

gaia whoami says which you are. If it says someone on your own account, check
that the key file exists and that only you can read it (chmod 600).
""")
