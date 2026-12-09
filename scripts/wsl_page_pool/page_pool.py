#!/usr/bin/env python3
"""WSL warm pool: keep in RAM the model files the NEXT gear shift will load;
clear the rest of the page cache.

On WSL, Linux's page cache counts against Windows (vmmemWSL) and WSL is slow to
give it back. Left alone it held ~26 GB, mostly logs and image layers, while
the model a gear shift had just loaded was already evicted. This keeps chosen
model files locked in RAM (mlock on a read-only mapping: the pages stay
cached and survive drop_caches), and clears the other cache when it grows past
a headroom.

What's held flips with the gear (Azrael's design, 2026-12-02): a loaded
model's file is dead weight in RAM (the GPU copy lives in VRAM; on the CPU
llama.cpp repacks the weights into its own memory), so the pool holds what
the current gear does NOT have loaded and the likely next one needs. Gear 1
holds gear 2's files (also park's); gear 2, park and sleep hold gear 1's;
training holds nothing. Cost: restarting a service reloads the current
gear's model from disk. Maintenance mode (the doctor's flag) also releases
it: you park her to get the machine back, not to keep 14 GB warm.

Arch has the tmpfs warm pool (scripts/seed_warm_pool.sh); this is for WSL.

Runs as root (systemd unit gaia-page-pool.service). Stdlib only.

  PAGE_POOL_DIR       model directory (default /gaia/gaia-instance/gaia-models)
  PAGE_POOL_GEARS     JSON {state: [names in the model dir]} of what each gear
                      loads (default GEAR_FILES); symlinks and directories are
                      followed, so a new bake behind core-gpu.gguf is picked up
  PAGE_POOL_HEADROOM_GB  other cache allowed before clearing (default 6)
  PAGE_POOL_MIN_AVAILABLE_GB  release the pool below this MemAvailable (default 4)
  PAGE_POOL_INTERVAL  seconds between cache checks (default 600)
  PAGE_POOL_POLL      seconds between gear checks (default 15)
  PAGE_POOL_AFTER_RESUME  seconds to do nothing after the host wakes (default 300)
  ORCHESTRATOR_URL    to skip clearing during a gear shift and release the pool
                      while training (MEDITATION) owns the machine
  DOCTOR_URL          maintenance flag (/maintenance/status); unreachable = not
                      in maintenance
"""

import ctypes
import json
import logging
import os
import signal
import sys
import time
import urllib.request

log = logging.getLogger("page_pool")

PROT_READ = 0x1
MAP_SHARED = 0x01
MAP_FAILED = ctypes.c_void_p(-1).value

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

GB = 1 << 30


def _env(name, default):
    return os.environ.get(name, default)


# What each gear has loaded (names in the model dir; see docker-compose env:
# CORE_GPU_MODEL_PATH, CORE_CPU_MODEL_PATH, GAIA_CPP_MMPROJ, GAIA_CPP_MTP_DRAFT,
# Prime's GPU /models/prime-nf4 and CPU /models/prime.gguf).
GEAR_FILES = {
    "awake":     ["core-gpu.gguf", "core-mmproj.gguf", "core-assistant.gguf", "prime.gguf"],
    "listening": ["core-gpu.gguf", "core-mmproj.gguf", "core-assistant.gguf", "prime.gguf"],
    "focusing":  ["prime-nf4", "core.gguf", "core-assistant.gguf"],
    "parked":    ["core.gguf", "core-assistant.gguf"],
    "sleep":     ["core.gguf", "core-assistant.gguf"],
}
# The likely next gear from each.
NEXT_GEARS = {
    "awake": ["focusing", "parked"], "listening": ["focusing", "parked"],
    "focusing": ["awake"], "parked": ["awake"], "sleep": ["awake"], "deep_sleep": ["awake"],
}


def pool_names(state, gears=None):
    """Files the next shift from `state` loads that `state` doesn't have loaded.
    None for an unknown state (keep what's held)."""
    gears = gears or GEAR_FILES
    if state in ("meditation", "maintenance"):
        return []
    if state not in NEXT_GEARS:
        return None
    loaded = set(gears.get(state, []))
    out = []
    for nxt in NEXT_GEARS[state]:
        for name in gears.get(nxt, []):
            if name not in loaded and name not in out:
                out.append(name)
    return out


class Pool:
    """Locked read-only mappings, keyed by (real path, inode, mtime)."""

    def __init__(self):
        self.held = {}   # key -> (addr, size, path)
        self.backoff_until = 0.0   # after a low-memory release

    def wanted(self, directory, names):
        out = {}
        for name in names:
            path = os.path.realpath(os.path.join(directory, name))
            if os.path.isdir(path):
                paths = [os.path.join(path, f) for f in sorted(os.listdir(path))
                         if f.endswith((".safetensors", ".gguf", ".bin"))]
            else:
                paths = [path]
            for p in paths:
                try:
                    st = os.stat(p)
                except OSError:
                    log.warning("pool file missing: %s", name)
                    continue
                if st.st_size:
                    out[(p, st.st_ino, int(st.st_mtime))] = st.st_size
        return out

    def lock(self, key, size):
        path = key[0]
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = _libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        finally:
            os.close(fd)
        if addr in (None, MAP_FAILED):
            raise OSError(ctypes.get_errno(), f"mmap {path}")
        if _libc.mlock(addr, size) != 0:
            err = ctypes.get_errno()
            _libc.munmap(addr, size)
            raise OSError(err, f"mlock {path}: {os.strerror(err)}")
        self.held[key] = (addr, size, path)

    def unlock(self, key):
        addr, size, _ = self.held.pop(key)
        _libc.munmap(addr, size)   # munmap drops the lock; pages stay cached

    def release_all(self):
        for key in list(self.held):
            self.unlock(key)

    def sync(self, directory, names):
        want = self.wanted(directory, names)
        for key in [k for k in self.held if k not in want]:
            log.info("pool: release %s", self.held[key][2])
            self.unlock(key)
        for key, size in want.items():
            if key in self.held:
                continue
            t = time.time()
            try:
                self.lock(key, size)
                log.info("pool: holding %s (%.1f GB, %.0f s)", key[0], size / GB, time.time() - t)
            except OSError as e:
                log.error("pool: could not hold %s: %s", key[0], e)

    @property
    def bytes(self):
        return sum(size for _, size, _ in self.held.values())


def meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    return out


def orchestrator_state(url):
    """(state, any_tier_loading), or (None, False) when unreachable."""
    try:
        with urllib.request.urlopen(f"{url}/lifecycle/state", timeout=5) as r:
            d = json.load(r)
    except Exception:  # noqa: BLE001 - unreachable or unreadable: state unknown
        return None, False
    loading = any(t.get("loading") for t in (d.get("tiers") or {}).values())
    return d.get("state"), loading


def maintenance_active(url):
    try:
        with urllib.request.urlopen(f"{url}/maintenance/status", timeout=5) as r:
            return bool(json.load(r).get("active"))
    except Exception:  # noqa: BLE001 - unreachable = not in maintenance
        return False


def should_clear(mi, headroom, loading):
    other = mi.get("Cached", 0) - mi.get("Mlocked", 0)
    return (not loading) and other > headroom, other


def drop_caches():
    os.sync()
    with open("/proc/sys/vm/drop_caches", "w") as f:
        f.write("1\n")


def tend_pool(pool, cfg, state, loading, now=None):
    """Hold what the next shift needs; let go for training or low memory.
    Nothing changes mid-shift; after a low-memory release it waits a cache
    interval before holding again."""
    now = now or time.time()
    if loading or state is None:
        return
    names = pool_names(state, cfg.get("gears"))
    if names is None:
        return
    if names and now < pool.backoff_until:
        return
    if not names and pool.held:
        log.info("pool: released (%s)", state)
    if names and meminfo().get("MemAvailable", 0) < cfg["min_avail"]:
        if pool.held:
            log.info("pool: released (memory low); retry in %d s", cfg["interval"])
            pool.release_all()
        pool.backoff_until = now + cfg["interval"]
        return
    pool.sync(cfg["dir"], names)


def tend_cache(pool, cfg, loading):
    mi = meminfo()
    clear, other = should_clear(mi, cfg["headroom"], loading)
    if clear:
        drop_caches()
        after = meminfo()
        log.info("cache: cleared %.1f GB (other cache was %.1f GB; pool %.1f GB)",
                 (mi["Cached"] - after["Cached"]) / GB, other / GB, pool.bytes / GB)


RESUME_GAP = 60


def clocks():
    return time.time(), time.clock_gettime(time.CLOCK_BOOTTIME)


def resumed(prev, now, poll):
    """Seconds the host slept between two ticks, or 0. The loop ticks every
    poll seconds; a much longer gap on the wall or boot clock is a sleep.
    Right after a wake the disk can stall (the WSL wake hang, 2026-12-09),
    and an overdue sync + drop_caches then waits in D state with everything
    else, so the pool stays quiet for a while."""
    gap = max(now[0] - prev[0], now[1] - prev[1])
    return gap if gap > poll + RESUME_GAP else 0


def cycle(pool, cfg, check_cache=True):
    state, loading = orchestrator_state(cfg["orch"])
    if state is not None and maintenance_active(cfg.get("doctor", "")):
        state = "maintenance"
    tend_pool(pool, cfg, state, loading)
    if check_cache:
        tend_cache(pool, cfg, loading)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    gears = _env("PAGE_POOL_GEARS", "")
    cfg = {
        "dir": _env("PAGE_POOL_DIR", "/gaia/gaia-instance/gaia-models"),
        "gears": json.loads(gears) if gears else None,
        "headroom": float(_env("PAGE_POOL_HEADROOM_GB", "6")) * GB,
        "min_avail": float(_env("PAGE_POOL_MIN_AVAILABLE_GB", "4")) * GB,
        "interval": int(_env("PAGE_POOL_INTERVAL", "600")),
        "poll": int(_env("PAGE_POOL_POLL", "15")),
        "orch": _env("ORCHESTRATOR_URL", "http://localhost:6410"),
        "doctor": _env("DOCTOR_URL", "http://localhost:6419"),
        "after_resume": int(_env("PAGE_POOL_AFTER_RESUME", "300")),
    }
    pool = Pool()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    log.info("page pool: next-gear files from %s, headroom %.0f GB", cfg["dir"], cfg["headroom"] / GB)
    last_cache = 0.0
    tick = clocks()
    quiet_until = 0.0
    while not stop:
        now = clocks()
        slept = resumed(tick, now, cfg["poll"])
        tick = now
        if slept:
            quiet_until = now[0] + cfg["after_resume"]
            log.info("host woke after %.0f s asleep; quiet for %d s", slept, cfg["after_resume"])
        if now[0] < quiet_until:
            for _ in range(cfg["poll"]):
                if stop:
                    break
                time.sleep(1)
            continue
        due = time.time() - last_cache >= cfg["interval"]
        try:
            cycle(pool, cfg, check_cache=due)
        except Exception:
            log.exception("cycle failed")
        if due:
            last_cache = time.time()
        tick = clocks()   # the gap is measured across the wait, not the work
        for _ in range(cfg["poll"]):
            if stop:
                break
            time.sleep(1)
    pool.release_all()


if __name__ == "__main__":
    main()
