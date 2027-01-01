"""Keep the file a wake reads warm in the page cache (yj81.1 part b).

A wake from PARKED loads Core's GPU weights (core-gpu.gguf, 9.1 GB). When
the file is still in Linux's page cache that takes 7-11 s; once evicted,
48-52 s from disk (2026-12-31, 2027-01-01), and the person who spoke waits
through it. Forty minutes after a wake only 0.8 GB of it was left.

While Core isn't on the GPU, this finds the evicted pages (mincore on a
read-only map: 0.1 s for the whole file) and reads only those back in
(pread, 537 MB/s measured: ~17 s for the whole file, in the background).
posix_fadvise(WILLNEED) was tried first: on this disk it read 1 MB in two
minutes. It is cache, not pinned memory: the kernel can still take it back.
Skipped when memory is short.

Env: WARM_GPU_FILE (1 on, 0 off), WARM_GPU_FILE_EVERY_S (300),
WARM_GPU_FILE_MIN_FREE_MB (6144: memory left free beyond the file),
WARM_GPU_FILE_MAX_MBPS (300: read rate cap).
"""
from __future__ import annotations

import ctypes
import logging
import os
import time
from typing import List, Optional, Tuple

logger = logging.getLogger("GAIA.Orchestrator.WarmKeep")


def enabled() -> bool:
    return os.environ.get("WARM_GPU_FILE", "1") == "1"


def every_s() -> float:
    return float(os.environ.get("WARM_GPU_FILE_EVERY_S", "300"))


def _mem_available_mb(meminfo: str = "/proc/meminfo") -> Optional[int]:
    try:
        with open(meminfo) as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def resident_pages(fd: int, size: int) -> bytes:
    """One byte per page of the file, bit 0 set when it is in the page cache."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    addr = libc.mmap(None, size, 1, 1, fd, 0)          # PROT_READ, MAP_SHARED
    if addr is None or addr == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), "mmap")
    try:
        vec = (ctypes.c_ubyte * ((size + _PAGE - 1) // _PAGE))()
        if libc.mincore(addr, size, vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        return bytes(vec)
    finally:
        libc.munmap(addr, size)


def missing_runs(vec: bytes, page: int = _PAGE) -> List[Tuple[int, int]]:
    """(offset, length) byte ranges of pages not in the cache."""
    runs, start = [], None
    for i, b in enumerate(vec):
        if not b & 1:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start * page, (i - start) * page))
            start = None
    if start is not None:
        runs.append((start * page, (len(vec) - start) * page))
    return runs


def warm(path: str, meminfo: str = "/proc/meminfo", residency=None) -> dict:
    """Read the evicted parts of `path` back into the page cache. Returns
    what it did, never raises. `residency(fd, size)` is for tests."""
    real = os.path.realpath(path or "")
    if not path or not real.endswith(".gguf") or not os.path.isfile(real):
        return {"ok": False, "skipped": "not a gguf file", "path": path}
    size = os.path.getsize(real)
    size_mb = size // (1024 * 1024)
    free = _mem_available_mb(meminfo)
    margin = int(os.environ.get("WARM_GPU_FILE_MIN_FREE_MB", "6144"))
    # MemAvailable counts reclaimable cache (this file's pages included), so
    # this only refuses when memory is really short.
    if free is not None and free < size_mb + margin:
        return {"ok": False, "skipped": "memory short", "mem_available_mb": free, "size_mb": size_mb}
    cap = float(os.environ.get("WARM_GPU_FILE_MAX_MBPS", "300")) * 1024 * 1024
    t0, read = time.time(), 0
    try:
        fd = os.open(real, os.O_RDONLY)
        try:
            vec = (residency or resident_pages)(fd, size)
            runs = missing_runs(vec)
            chunk = 8 << 20
            for off, length in runs:
                end = min(off + length, size)
                while off < end:
                    got = len(os.pread(fd, min(chunk, end - off), off))
                    if not got:
                        break
                    off += got
                    read += got
                    if cap > 0:
                        ahead = read / cap - (time.time() - t0)
                        if ahead > 0:
                            time.sleep(ahead)
        finally:
            os.close(fd)
    except OSError as e:
        return {"ok": False, "error": str(e), "read_mb": read >> 20}
    return {"ok": True, "path": real, "size_mb": size_mb, "read_mb": read >> 20,
            "missing_before_mb": sum(n for _, n in runs) >> 20, "mem_available_mb": free,
            "elapsed_s": round(time.time() - t0, 1)}
