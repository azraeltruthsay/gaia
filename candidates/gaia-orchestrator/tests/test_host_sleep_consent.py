"""Sleep consent: Windows asks before an idle sleep (8xr4.2)."""
import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient

from gaia_orchestrator.host_bridge import CONSENT_RETRY_MIN_S, CONSENT_YES_TTL_S, HostBridge, make_router
from test_host_bridge_8xr4 import Clock, World, settle


class Core:
    """Stand-in for gaia-core's /sleep/host-consent, -pause and -resume."""

    def __init__(self, answer=None, recheck=None, delay=0.0):
        self.answer = answer or {"state": "yes", "basis": "asleep", "reason": "asleep, nothing due"}
        self.recheck = recheck or {"state": "yes", "basis": "facts", "reason": "clear"}
        self.delay, self.calls = delay, []

    async def ask(self, idle_s, facts_only):
        self.calls.append(("recheck" if facts_only else "ask", idle_s))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.recheck if facts_only else self.answer

    async def pause(self, ttl):
        self.calls.append(("pause", ttl))

    async def resume(self):
        self.calls.append(("resume",))


def make(tmp_path, core, clock=None, world=None):
    clock, world = clock or Clock(), world or World()
    b = HostBridge(tmp_path / "hb" / "state.json", now=clock, system_holds=lambda: world.system,
                   gpu_free=lambda: world.free, current_gear=lambda: world.gear, prepare=world.prepare,
                   restore=world.restore, ask_consent=core.ask, pause_tasks=core.pause,
                   resume_tasks=core.resume)
    return b, clock, world


def test_asleep_is_yes_at_once_and_pauses_her_tasks(tmp_path):
    async def go():
        core = Core()
        b, clock, _ = make(tmp_path, core)
        v = await b.request_consent("helper", 2700)
        await settle()
        assert v["state"] == "yes" and v["basis"] == "asleep" and v["expires_at"]
        assert ("pause", CONSENT_YES_TTL_S + 60) in core.calls
        assert await b.use_consent(v["id"]) is None            # rechecked, still yes: used up
        assert core.calls[-1] == ("recheck", 0.0)
        again = await b.use_consent(v["id"])
        assert again["reply"] == "no" and "already used" in again["reason"]
    asyncio.run(go())


def test_a_slow_answer_is_pending_then_polled(tmp_path):
    async def go():
        core = Core(answer={"state": "no", "basis": "asked", "reason": "I'm mid-thought", "retry_after_s": 60},
                    delay=3.5)
        b, _, _ = make(tmp_path, core)
        v = await b.request_consent("helper", 2700)
        assert v["state"] == "pending" and v["wait_s"] == 180      # gear 1: asked on the GPU
        await asyncio.sleep(0.8)
        v = b.get_consent(v["id"])
        assert v["state"] == "no" and v["reason"] == "I'm mid-thought"
        assert v["retry_after_s"] == CONSENT_RETRY_MIN_S           # her no: never sooner than 15 min
    asyncio.run(go())


def test_a_hold_is_no_without_asking_and_no_answer_in_time_is_no(tmp_path):
    async def go():
        core = Core(delay=30)
        b, clock, world = make(tmp_path, core)
        b.add_hold("claude-wsl", "a deploy is running", 600)
        v = await b.request_consent("helper", 2700)
        assert v["state"] == "no" and "a deploy is running" in v["reason"] and not core.calls
        b.holds.clear()
        world.gear = "P"
        v = await b.request_consent("helper", 2700)
        assert v["state"] == "pending" and v["wait_s"] == 600      # on the CPU she may take minutes
        clock.t += 601
        assert b.get_consent(v["id"])["state"] == "no"
        assert b.get_consent(v["id"])["reason"] == "no answer in time"
        for t in list(b._tasks):
            t.cancel()
    asyncio.run(go())


def test_a_yes_expires_or_is_withdrawn_and_her_tasks_resume(tmp_path):
    async def go():
        core = Core()
        b, clock, _ = make(tmp_path, core)
        v = await b.request_consent("helper", 2700)
        clock.t += CONSENT_YES_TTL_S + 1
        assert b.get_consent(v["id"])["state"] == "no"
        await settle()
        assert core.calls[-1] == ("resume",)
        r = await b.use_consent(v["id"])
        assert r["reply"] == "no" and r["reply"] != "not_yet"
        v2 = await b.request_consent("helper", 2700)
        w = b.withdraw_consent(v2["id"])
        await settle()
        assert w["withdrawn"] and w["state"] == "no" and core.calls[-1] == ("resume",)
        assert b.withdraw_consent("c_missing") is None
    asyncio.run(go())


def test_changed_facts_at_the_last_moment_are_no(tmp_path):
    async def go():
        core = Core(recheck={"state": "no", "basis": "facts", "reason": "someone spoke with her", "retry_after_s": 900})
        b, _, _ = make(tmp_path, core)
        v = await b.request_consent("helper", 2700)
        r = await b.use_consent(v["id"])
        assert r["reply"] == "no" and "someone spoke with her" in r["reason"]
        assert (await b.use_consent("c_unknown"))["reply"] == "no"
    asyncio.run(go())


def test_resumed_ends_a_yes(tmp_path):
    async def go():
        core = Core()
        b, _, _ = make(tmp_path, core)
        v = await b.request_consent("helper", 2700)
        await b.use_consent(v["id"])
        b.notice("resumed", "helper")
        await settle()
        assert ("resume",) in core.calls
    asyncio.run(go())


def test_preparing_survives_an_orchestrator_restart(tmp_path):
    """The resumed notice comes after the containers are back: the gear to
    restore is read from the state file by a new process."""
    async def go():
        core = Core()
        b, clock, world = make(tmp_path, core)
        b.notice("sleep", "helper")
        await settle()
        assert b.preparing["prior_gear"] == "1"
        fresh = World()
        b2, _, _ = make(tmp_path, core, clock=clock, world=fresh)   # a new orchestrator
        assert b2.preparing and b2.preparing["prior_gear"] == "1"
        r = b2.notice("resumed", "helper")
        await settle()
        assert r["restoring"] == "1" and fresh.calls[-1] == ("restore", "1") and b2.preparing is None
    asyncio.run(go())


def test_http_consent_flow(tmp_path):
    core = Core()
    b, _, world = make(tmp_path, core)
    app = FastAPI()
    app.include_router(make_router(lambda: b, token=lambda: "s3cret"))
    c = TestClient(app)
    H = {"X-Host-Bridge-Token": "s3cret"}
    assert c.post("/host/sleep-consent", json={"idle_s": 2700}).status_code == 401
    v = c.post("/host/sleep-consent", json={"source": "helper", "idle_s": 2700}, headers=H).json()
    assert v["state"] == "yes" and set(v) >= {"id", "basis", "reason", "retry_after_s", "expires_at", "wait_s"}
    assert c.get(f"/host/sleep-consent/{v['id']}", headers=H).json()["state"] == "yes"
    assert c.get("/host/sleep-consent/c_missing", headers=H).status_code == 404
    world.free = True
    assert c.post("/host/notice", json={"kind": "sleep", "consent_id": v["id"]}, headers=H).json()["reply"] == "ready"
    again = c.post("/host/notice", json={"kind": "sleep", "consent_id": v["id"]}, headers=H).json()
    assert again["reply"] == "no"
    assert c.delete(f"/host/sleep-consent/{v['id']}", headers=H).json()["withdrawn"] is True
    assert c.post("/host/notice", json={"kind": "sleep"}, headers=H).json()["reply"] == "ready"   # tray: unchanged
