"""One drill run at a time: Simon Says and the Serenity run share this lock.

Both talk to her for minutes and Serenity's tier B stops candidates; run
together, each would grade the other's noise. A file lock under /shared, so
it also holds against a second monkey process. flock locks belong to the
open file, so two acquires in this one process exclude each other too.
"""
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

LOCK_PATH = Path(os.environ.get("SHARED_DIR", "/shared")) / "monkey" / "drill.lock"


class Busy(RuntimeError):
    """Another drill run holds the lock."""


def holder() -> dict | None:
    """Who holds the lock, as written by the holder, or None when it's free."""
    try:
        fd = os.open(LOCK_PATH, os.O_RDONLY)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            try:
                return json.loads(LOCK_PATH.read_text() or "{}") or {"run": "unknown"}
            except (OSError, ValueError):
                return {"run": "unknown"}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


class Handle:
    def __init__(self, fd: int):
        self.fd = fd

    def release(self):
        if self.fd is None:
            return
        try:
            os.ftruncate(self.fd, 0)
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None


def acquire(kind: str, run_id: str = "") -> Handle:
    """Take the drill lock now or raise Busy. Release from any thread."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise Busy(f"a drill run is already going: {holder() or 'unknown'}")
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps({"kind": kind, "run": run_id, "since": time.time()}).encode())
    return Handle(fd)


@contextmanager
def hold(kind: str, run_id: str = ""):
    """Hold the drill lock for the block; Busy at once if it's taken."""
    h = acquire(kind, run_id)
    try:
        yield h
    finally:
        h.release()
