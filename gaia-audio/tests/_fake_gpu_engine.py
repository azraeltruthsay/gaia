"""A stand-in engine for test_gpu_worker: runs in the spawned child."""
import os


class FakeEngine:
    def __init__(self, fail_load: bool = False, subprocess: bool = False):
        self.fail_load = fail_load
        self.vram_mb = 0

    def load(self):
        if self.fail_load:
            raise ValueError("no such model")
        self.vram_mb = 123

    def pid(self):
        return os.getpid()

    def echo(self, x, scale=1):
        return {"x": x * scale}

    def boom(self):
        raise KeyError("bad input")

    def crash(self):
        os._exit(3)
