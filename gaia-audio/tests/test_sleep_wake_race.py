"""A /sleep that arrives while /wake is still loading must leave the service asleep."""
import asyncio

from gaia_audio import main
from gaia_audio.status import status_tracker


class SlowGPU:
    """wake() and sleep() share one lock, like GPUManager."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.loaded = False

    async def wake(self):
        async with self.lock:
            await asyncio.sleep(0.05)
            self.loaded = True

    async def sleep(self):
        async with self.lock:
            self.loaded = False


def test_sleep_during_background_wake_ends_sleeping(monkeypatch):
    gpu = SlowGPU()
    monkeypatch.setattr(main, "gpu_manager", gpu)

    async def run():
        await main.wake_mode()
        await asyncio.sleep(0)  # let the background wake take the lock
        await main.sleep_mode()
        await asyncio.sleep(0.1)  # anything still pending finishes

    asyncio.run(run())
    assert not gpu.loaded
    assert status_tracker.muted is True
    assert status_tracker.state == "sleeping"


def test_plain_wake_ends_idle(monkeypatch):
    gpu = SlowGPU()
    monkeypatch.setattr(main, "gpu_manager", gpu)

    async def run():
        await main.wake_mode()
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert gpu.loaded and status_tracker.state == "idle" and status_tracker.muted is False
