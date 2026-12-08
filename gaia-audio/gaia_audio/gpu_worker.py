"""Run a GPU engine in a child process, so unloading it frees the whole GPU.

Why (8xr4.28.6): once a process touches CUDA it keeps a CUDA context
(~260-320 MB measured on the RTX 5080 under WSL) until it exits.
``del model`` + ``torch.cuda.empty_cache()`` frees the weights but never the
context, so gaia-audio reported 0 MB "asleep" while still holding ~259 MB, and
the host could not reach its suspend floor. A child process that exits on
unload gives all of it back.

The child builds the engine from an import path (``module:Class``) with the
given kwargs, calls ``load()``, reports ``vram_mb``, then answers method calls
over a pipe until told to stop or the parent goes away. Arguments and results
must pickle (numpy arrays and plain dicts do).
"""

from __future__ import annotations

import importlib
import logging
import multiprocessing as mp
import os
import threading
import traceback
from typing import Any

logger = logging.getLogger("GAIA.Audio.GPUWorker")

LOAD_TIMEOUT_S = float(os.environ.get("AUDIO_GPU_WORKER_LOAD_TIMEOUT", "300"))
STOP_TIMEOUT_S = 10.0


def subprocess_enabled() -> bool:
    """AUDIO_GPU_SUBPROCESS=0 keeps GPU engines in-process (old behaviour)."""
    return os.environ.get("AUDIO_GPU_SUBPROCESS", "1").strip().lower() not in ("0", "false", "no", "off")


def _serve(factory: str, kwargs: dict, conn) -> None:
    """Child process: build + load the engine, then answer calls."""
    try:
        mod_name, cls_name = factory.split(":", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        engine = cls(**kwargs)
        engine.load()
        conn.send(("ready", int(getattr(engine, "vram_mb", 0))))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return  # parent gone
        if msg is None:
            return
        method, args, kw = msg
        try:
            conn.send(("ok", getattr(engine, method)(*args, **kw)))
        except BaseException as e:  # report, keep serving
            conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


class GPUWorker:
    """Parent-side handle for one engine living in a child process."""

    def __init__(self, factory: str, kwargs: dict, name: str = "engine") -> None:
        self.factory = factory
        self.kwargs = kwargs
        self.name = name
        self.vram_mb = 0
        self._proc: mp.process.BaseProcess | None = None
        self._conn = None
        self._lock = threading.Lock()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start(self) -> None:
        """Spawn the child and wait until its engine has loaded."""
        with self._lock:
            if self.alive:
                return
            ctx = mp.get_context("spawn")  # never fork a process holding CUDA/threads
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_serve, args=(self.factory, self.kwargs, child),
                               name=f"gaia-audio-{self.name}", daemon=True)
            proc.start()
            child.close()
            if not parent.poll(LOAD_TIMEOUT_S):
                self._kill(proc)
                raise RuntimeError(f"{self.name} worker did not load within {LOAD_TIMEOUT_S:.0f}s")
            try:
                status, payload = parent.recv()
            except EOFError:
                self._kill(proc)
                raise RuntimeError(f"{self.name} worker died while loading (exit {proc.exitcode})")
            if status != "ready":
                self._kill(proc)
                raise RuntimeError(f"{self.name} worker failed to load:\n{payload}")
            self._proc, self._conn, self.vram_mb = proc, parent, payload
            logger.info("%s loaded in worker pid %s (%d MB)", self.name, proc.pid, payload)

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if not self.alive:
                raise RuntimeError(f"{self.name} not loaded")
            try:
                self._conn.send((method, args, kwargs))
                status, payload = self._conn.recv()
            except (EOFError, OSError, BrokenPipeError):
                self._reset()
                raise RuntimeError(f"{self.name} worker died during {method}")
        if status != "ok":
            raise RuntimeError(f"{self.name}.{method} failed in worker: {payload}")
        return payload

    def stop(self) -> None:
        """Stop the child; its exit releases all its GPU memory, context included."""
        with self._lock:
            proc, conn = self._proc, self._conn
            if proc is None:
                return
            try:
                conn.send(None)
            except (OSError, BrokenPipeError):
                pass
            proc.join(STOP_TIMEOUT_S)
            if proc.is_alive():
                logger.warning("%s worker ignored stop; killing pid %s", self.name, proc.pid)
                self._kill(proc)
            self._reset()
            logger.info("%s worker stopped", self.name)

    def _reset(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self._proc, self._conn, self.vram_mb = None, None, 0

    @staticmethod
    def _kill(proc) -> None:
        proc.kill()
        proc.join(5)
