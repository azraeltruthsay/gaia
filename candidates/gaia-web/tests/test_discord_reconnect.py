"""k6xc: a failed Discord start must be retried, not swallowed.

On 2026-12-18 gaia-web came up before DNS was ready; bot.start() raised once,
start() caught it and returned, and nothing ever tried again (~43 h offline).
These tests drive DiscordInterface.run_forever() and start() with fake bots:
no network, no Discord.
"""
import asyncio

import pytest

from gaia_web import discord_interface as di


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.setattr(di, "_conn", {
        "state": "not_started", "since": None, "attempts": 0, "failures": 0,
        "last_error": None, "next_retry_at": None,
    })
    monkeypatch.setattr(di, "_stop_requested", False)
    monkeypatch.setattr(di, "_stop_event", None)
    monkeypatch.setattr(di, "_stop_event_loop", None)
    monkeypatch.setattr(di, "_bot", None)
    monkeypatch.setattr(di, "_bot_loop", None)
    yield


def _iface():
    return di.DiscordInterface("fake-token", "http://core.invalid:1")


class _Sleeps:
    """A patched backoff sleep that records each delay."""

    def __init__(self, stop_after=None):
        self.delays = []
        self.stop_after = stop_after

    async def __call__(self, delay):
        self.delays.append(delay)
        if self.stop_after is not None and len(self.delays) >= self.stop_after:
            di.stop_discord_bot()


def test_start_fails_once_then_succeeds():
    iface = _iface()
    calls = []

    async def fake_start():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("Cannot connect to host discord.invalid:443 [Temporary failure in name resolution]")
        # Second attempt: a session that runs until a deliberate stop.
        assert di._conn["state"] == "connecting"
        di._set_conn_state("ready", failures=0, last_error=None, next_retry_at=None)
        di.stop_discord_bot()
        return True

    iface.start = fake_start
    sleeps = _Sleeps()
    asyncio.run(iface.run_forever(sleep=sleeps))

    assert len(calls) == 2
    assert sleeps.delays == [di.RETRY_BACKOFF_START_S]
    assert di._conn["state"] == "stopped"
    assert di._conn["attempts"] == 2


def test_deliberate_stop_does_not_retry():
    iface = _iface()
    calls = []

    async def fake_start():
        calls.append(1)
        di.stop_discord_bot()  # bot.close() makes bot.start() return normally
        return True

    iface.start = fake_start
    sleeps = _Sleeps()
    asyncio.run(iface.run_forever(sleep=sleeps))

    assert calls == [1]
    assert sleeps.delays == []
    assert di._conn["state"] == "stopped"


def test_failure_raised_during_stop_is_not_retried():
    iface = _iface()

    async def fake_start():
        di.stop_discord_bot()
        raise RuntimeError("Session is closed")

    iface.start = fake_start
    sleeps = _Sleeps()
    asyncio.run(iface.run_forever(sleep=sleeps))
    assert sleeps.delays == []
    assert di._conn["state"] == "stopped"


def test_repeated_failures_back_off_to_a_cap_and_keep_retrying():
    iface = _iface()
    calls = []
    seen_states = []

    async def fake_start():
        calls.append(1)
        raise OSError("Temporary failure in name resolution")

    iface.start = fake_start

    class _Rec(_Sleeps):
        async def __call__(self, delay):
            seen_states.append(di.get_discord_status())
            await super().__call__(delay)

    sleeps = _Rec(stop_after=12)
    asyncio.run(iface.run_forever(sleep=sleeps))

    assert sleeps.delays == [5, 10, 20, 40, 80, 160, 300, 300, 300, 300, 300, 300]
    assert max(sleeps.delays) == di.RETRY_BACKOFF_MAX_S
    assert len(calls) == 12  # retried every time, never gave up
    # While waiting, /health's view says so truthfully.
    st = seen_states[-1]
    assert st["connected"] is False
    assert st["status"] == "retrying"
    assert st["failures"] == 12
    assert "name resolution" in st["last_error"]
    assert st["next_retry_in_s"] is not None


def test_unexpected_normal_return_is_retried():
    """bot.start() ending with no stop request is not a clean stop."""
    iface = _iface()
    calls = []

    async def fake_start():
        calls.append(1)
        return True

    iface.start = fake_start
    sleeps = _Sleeps(stop_after=2)
    asyncio.run(iface.run_forever(sleep=sleeps))
    assert len(calls) == 2
    assert sleeps.delays == [5, 10]


def test_missing_library_is_permanent():
    iface = _iface()

    async def fake_start():
        return False

    iface.start = fake_start
    sleeps = _Sleeps()
    asyncio.run(iface.run_forever(sleep=sleeps))
    assert sleeps.delays == []
    assert di._conn["state"] == "failed"


def test_task_cancellation_stops_the_supervisor():
    iface = _iface()

    async def fake_start():
        await asyncio.sleep(3600)

    iface.start = fake_start

    async def main():
        task = asyncio.create_task(iface.run_forever(sleep=_Sleeps()))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert di._conn["state"] == "stopped"


def test_stop_wakes_a_backoff_wait():
    """The real backoff wait returns as soon as stop_discord_bot() is called."""
    iface = _iface()

    async def main():
        loop = asyncio.get_running_loop()
        loop.call_later(0.05, di.stop_discord_bot)
        t = loop.time()
        await iface._wait_before_retry(60)
        return loop.time() - t

    assert asyncio.run(main()) < 5


class _FakeBot:
    """Stands in for discord.ext.commands.Bot inside start()."""

    instances = []
    fail_next = []

    def __init__(self, *a, **kw):
        self.closed = False
        self.close_calls = 0
        _FakeBot.instances.append(self)

    def event(self, fn):
        return fn

    def command(self, *a, **kw):
        return lambda fn: fn

    def is_ready(self):
        return False

    def is_closed(self):
        return self.closed

    async def close(self):
        self.close_calls += 1
        self.closed = True

    async def start(self, token):
        if _FakeBot.fail_next and _FakeBot.fail_next.pop(0):
            raise OSError("Temporary failure in name resolution")
        await self.close()  # a session that ends on a deliberate close


def test_start_reraises_closes_and_builds_a_fresh_bot(monkeypatch):
    from discord.ext import commands
    monkeypatch.setattr(commands, "Bot", _FakeBot)
    monkeypatch.setattr(_FakeBot, "instances", [])
    monkeypatch.setattr(_FakeBot, "fail_next", [True, False])
    iface = _iface()

    with pytest.raises(OSError):
        asyncio.run(iface.start())
    first = _FakeBot.instances[0]
    assert first.closed and first.close_calls == 1  # half-open client closed

    assert asyncio.run(iface.start()) is True
    assert len(_FakeBot.instances) == 2  # a retry gets a fresh client
    assert _FakeBot.instances[1] is not first


def test_status_reports_not_started_and_stopped():
    assert di.get_discord_status()["status"] == "not_started"
    di.stop_discord_bot()
    st = di.get_discord_status()
    assert st["status"] == "stopped" and st["connected"] is False


def test_health_reports_discord(client):
    data = client.get("/health").json()
    assert data["status"] == "healthy"
    assert "discord" in data
    assert data["discord"]["connected"] is False
