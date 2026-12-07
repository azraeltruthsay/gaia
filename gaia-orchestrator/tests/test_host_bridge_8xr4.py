"""Host bridge ledger + HTTP (8xr4.28.2). Spec: knowledge/blueprints/HOST_BRIDGE.md."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gaia_orchestrator.host_bridge import MAX_HOLD_TTL_S, HostBridge, make_router


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class World:
    """Stand-in for the orchestrator: a gear, a GPU, and what prepare/restore did."""

    def __init__(self):
        self.gear = "1"
        self.free = False
        self.system = []
        self.calls = []

    async def prepare(self):
        self.calls.append("prepare")
        self.free = True
        self.gear = "0"

    async def restore(self, gear):
        self.calls.append(("restore", gear))
        self.free = False
        self.gear = gear


def make(tmp_path, clock=None, world=None):
    clock = clock or Clock()
    world = world or World()
    b = HostBridge(tmp_path / "host_bridge" / "state.json", now=clock,
                   system_holds=lambda: world.system, gpu_free=lambda: world.free,
                   current_gear=lambda: world.gear, prepare=world.prepare,
                   restore=world.restore)
    return b, clock, world


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


# ── holds ──────────────────────────────────────────────────────────────

def test_hold_expires_unless_renewed(tmp_path):
    b, clock, _ = make(tmp_path)
    h = b.add_hold("gaia-study", "training", 60)
    assert b.status()["awake_required"]
    clock.t += 50
    assert b.renew_hold(h["id"], 60)
    clock.t += 50
    assert [x["id"] for x in b.live_holds()] == [h["id"]]
    clock.t += 11
    assert b.live_holds() == []
    assert not b.status()["awake_required"]
    assert b.renew_hold(h["id"], 60) is None  # expired holds can't be revived


def test_ttl_is_capped_and_must_be_positive(tmp_path):
    b, clock, _ = make(tmp_path)
    h = b.add_hold("x", "y", 10 ** 9)
    assert h["expires_at"] - clock.t == MAX_HOLD_TTL_S
    with pytest.raises(ValueError):
        b.add_hold("x", "y", 0)


def test_holds_survive_restart(tmp_path):
    b, clock, world = make(tmp_path)
    h = b.add_hold("gaia-study", "training", 600)
    b2, _, _ = make(tmp_path, clock, world)
    assert [x["id"] for x in b2.live_holds()] == [h["id"]]


def test_release(tmp_path):
    b, _, _ = make(tmp_path)
    h = b.add_hold("a", "b", 60)
    assert b.release_hold(h["id"]) and not b.release_hold(h["id"])
    assert b.live_holds() == []


def test_system_holds_count_and_have_no_eta(tmp_path):
    b, _, world = make(tmp_path)
    world.system = [{"id": "sys:meditation", "holder": "orchestrator", "reason": "training (MEDITATION)"}]
    st = b.status()
    assert st["awake_required"] and st["holds"][0]["system"]
    r = b.notice("sleep", "helper")
    assert r["reply"] == "not_yet" and r["eta_s"] is None
    assert "MEDITATION" in r["reason"]


# ── notices ────────────────────────────────────────────────────────────

def test_sleep_with_hold_is_refused_with_reason_and_eta(tmp_path):
    async def go():
        b, _, world = make(tmp_path)
        b.add_hold("gaia-study", "training run", 720)
        r = b.notice("sleep", "helper")
        await settle()
        assert r["reply"] == "not_yet" and r["eta_s"] == 720
        assert "gaia-study: training run" in r["reason"]
        assert world.calls == []  # nothing released while held
        assert b.preparing is None
    asyncio.run(go())


def test_sleep_releases_gpu_then_ready_then_resume_restores(tmp_path):
    async def go():
        b, _, world = make(tmp_path)
        r = b.notice("sleep", "helper")
        assert r["reply"] == "not_yet" and r["reason"] == "releasing the GPU"
        await settle()
        assert world.calls == ["prepare"]
        st = b.status()
        assert st["gpu_free"] and st["preparing"]["prior_gear"] == "1"
        assert st["awake_required"]  # keep the wake lock until the helper decides
        assert b.notice("sleep", "helper")["reply"] == "ready"
        assert world.calls == ["prepare"]  # not prepared twice
        r = b.notice("resumed", "helper")
        await settle()
        assert r["restoring"] == "1"
        assert world.calls[-1] == ("restore", "1")
        assert b.preparing is None
    asyncio.run(go())


def test_already_free_is_ready_without_preparing(tmp_path):
    b, _, world = make(tmp_path)
    world.free = True
    assert b.notice("reboot", "hostctl")["reply"] == "ready"
    assert b.preparing is None


def test_suspending_releases_even_with_holds(tmp_path):
    async def go():
        b, _, world = make(tmp_path)
        b.add_hold("gaia-study", "training", 600)
        assert b.notice("suspending", "helper")["reply"] == "ack"
        await settle()
        assert world.calls == ["prepare"]
    asyncio.run(go())


def test_resume_without_prepare_restores_nothing(tmp_path):
    async def go():
        b, _, world = make(tmp_path)
        assert b.notice("resumed", "helper")["restoring"] is None
        await settle()
        assert world.calls == []
    asyncio.run(go())


def test_cancel_restores_prior_gear(tmp_path):
    async def go():
        b, _, world = make(tmp_path)
        b.notice("sleep", "helper")
        await settle()
        assert b.cancel_preparing()["restoring"] == "1"
        await settle()
        assert world.calls == ["prepare", ("restore", "1")]
    asyncio.run(go())


def test_informational_and_unknown_notices(tmp_path):
    b, _, world = make(tmp_path)
    assert b.notice("update_pending", "helper", "KB5099999")["reply"] == "ack"
    assert b.status()["last_notice"]["kind"] == "update_pending"
    with pytest.raises(ValueError):
        b.notice("format_c", "helper")


def test_prepare_failure_does_not_raise(tmp_path):
    async def go():
        b, _, world = make(tmp_path)

        async def boom():
            raise RuntimeError("gpu wedged")
        b._prepare = boom
        assert b.notice("sleep", "helper")["reply"] == "not_yet"
        await settle()
    asyncio.run(go())


# ── requests + heartbeat ───────────────────────────────────────────────

def test_requests_dedupe_until_resolved(tmp_path):
    b, _, _ = make(tmp_path)
    r1 = b.file_request("wsl_restart", "gaia-core stuck in GPU driver", by="doctor")
    r2 = b.file_request("wsl_restart", "still stuck", by="doctor")
    assert r1["id"] == r2["id"] and r2["count"] == 2
    b.resolve_request(r1["id"], "azrael", "restarted WSL")
    assert b.open_requests() == []
    assert b.file_request("wsl_restart", "again")["id"] != r1["id"]
    with pytest.raises(ValueError):
        b.file_request("rm_rf", "no")


def test_helper_goes_stale(tmp_path):
    b, clock, _ = make(tmp_path)
    assert b.status()["helper"] is None
    b.heartbeat({"version": "0.1", "idle_s": 3})
    assert b.status()["helper"]["stale"] is False
    clock.t += 120
    assert b.status()["helper"]["stale"] is True


def test_corrupt_state_starts_empty(tmp_path):
    p = tmp_path / "host_bridge" / "state.json"
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    b, _, _ = make(tmp_path)
    assert b.live_holds() == []


# ── HTTP ───────────────────────────────────────────────────────────────

def client(tmp_path, token="s3cret"):
    b, clock, world = make(tmp_path)
    app = FastAPI()
    app.include_router(make_router(lambda: b, token=lambda: token))
    return TestClient(app), b


def test_status_is_open_but_changes_need_the_token(tmp_path):
    c, _ = client(tmp_path)
    assert c.get("/host/status").status_code == 200
    body = {"holder": "x", "reason": "y", "ttl_s": 60}
    assert c.post("/host/holds", json=body).status_code == 401
    assert c.post("/host/holds", json=body, headers={"X-Host-Bridge-Token": "nope"}).status_code == 401
    r = c.post("/host/holds", json=body, headers={"X-Host-Bridge-Token": "s3cret"})
    assert r.status_code == 200 and r.json()["id"].startswith("h_")
    assert c.get("/host/status").json()["awake_required"] is True


def test_no_token_configured_fails_closed(tmp_path):
    c, _ = client(tmp_path, token=None)
    r = c.post("/host/notice", json={"kind": "sleep"}, headers={"X-Host-Bridge-Token": ""})
    assert r.status_code == 503


def test_http_flow(tmp_path):
    c, b = client(tmp_path)
    H = {"X-Host-Bridge-Token": "s3cret"}
    hid = c.post("/host/holds", json={"holder": "s", "reason": "t", "ttl_s": 60}, headers=H).json()["id"]
    assert c.post(f"/host/holds/{hid}/renew", json={"ttl_s": 30}, headers=H).status_code == 200
    assert c.post("/host/holds/h_missing/renew", json={"ttl_s": 30}, headers=H).status_code == 404
    assert c.post("/host/notice", json={"kind": "sleep"}, headers=H).json()["reply"] == "not_yet"
    assert c.delete(f"/host/holds/{hid}", headers=H).json() == {"released": True}
    assert c.post("/host/notice", json={"kind": "bogus"}, headers=H).status_code == 400
    rid = c.post("/host/requests", json={"kind": "wsl_restart", "reason": "stuck"}, headers=H).json()["id"]
    assert len(c.get("/host/requests").json()["requests"]) == 1
    assert c.post(f"/host/requests/{rid}/resolve", json={"by": "azrael"}, headers=H).status_code == 200
    hb = c.post("/host/heartbeat", json={"version": "0.1"}, headers=H).json()
    assert hb["ok"] is True


# ── orchestrator wiring (main._make_host_bridge) ───────────────────────

class FakeMatrix:
    def __init__(self):
        self.levels = {"core": "conscious", "prime": "subconscious"}
        self.moving = set()
        self.meditating = False
        self.calls = []

    def get_matrix(self):
        return {t: {"actual": a, "transitioning": t in self.moving} for t, a in self.levels.items()}

    def _is_meditation_active(self):
        return self.meditating

    async def deep_sleep(self):
        self.calls.append("deep_sleep")
        self.levels = {"core": "unconscious", "prime": "unconscious"}

    async def awake(self):
        self.calls.append("awake")
        self.levels = {"core": "conscious", "prime": "subconscious"}

    async def focusing(self):
        self.calls.append("focusing")

    async def parked(self):
        self.calls.append("parked")


class FakeGPU:
    def __init__(self, audio_awake=True):
        self.calls = []
        self.awake = audio_awake

    async def audio_awake(self):
        return self.awake

    async def sleep_audio(self):
        self.calls.append("sleep_audio")
        return True

    async def wake_audio(self):
        self.calls.append("wake_audio")
        return True


def test_orchestrator_wiring(tmp_path, monkeypatch):
    import types
    from gaia_orchestrator import main as m

    cm, gpu = FakeMatrix(), FakeGPU()
    monkeypatch.setattr(m, "_consciousness_matrix", cm)
    monkeypatch.setattr(m, "_gpu_manager", gpu)
    b = m._make_host_bridge(types.SimpleNamespace(state_dir=tmp_path / "orchestrator"))
    assert b.state_path == tmp_path / "host_bridge" / "state.json"

    async def go():
        assert b.status()["gear"] == "1" and not b.gpu_free()
        cm.meditating = True
        cm.moving = {"prime"}
        ids = {h["id"] for h in b.live_holds()}
        assert ids == {"sys:meditation", "sys:shift:prime"}
        assert b.notice("sleep", "helper")["reply"] == "not_yet"
        cm.meditating, cm.moving = False, set()

        assert b.notice("sleep", "helper")["reply"] == "not_yet"
        await settle()
        assert cm.calls == ["deep_sleep"] and gpu.calls == ["sleep_audio"]
        assert b.gpu_free() and b.notice("sleep", "helper")["reply"] == "ready"

        b.notice("resumed", "helper")
        await settle()
        assert gpu.calls[-1] == "wake_audio" and cm.calls[-1] == "awake"
        assert not b.gpu_free()  # audio is back on the GPU
    asyncio.run(go())


def test_restore_never_wakes_audio_that_was_asleep(tmp_path, monkeypatch):
    """2026-12-07: restore woke a sleeping gaia-audio (unmuted the mic, +1.8 GB)."""
    import types
    from gaia_orchestrator import main as m

    cm, gpu = FakeMatrix(), FakeGPU(audio_awake=False)
    monkeypatch.setattr(m, "_consciousness_matrix", cm)
    monkeypatch.setattr(m, "_gpu_manager", gpu)
    b = m._make_host_bridge(types.SimpleNamespace(state_dir=tmp_path / "orchestrator"))

    async def go():
        b.notice("sleep", "helper")
        await settle()
        assert gpu.calls == ["sleep_audio"]
        b.notice("resumed", "helper")
        await settle()
        assert "wake_audio" not in gpu.calls and cm.calls[-1] == "awake"
        # cancel path too
        b.notice("sleep", "helper")
        await settle()
        b.cancel_preparing()
        await settle()
        assert "wake_audio" not in gpu.calls
    asyncio.run(go())
