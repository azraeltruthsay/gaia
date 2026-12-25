"""yj81.1: the web chat's stop button forwards to gaia-core as the web source,
for the web chat's own sessions only."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gaia_web import discord_interface
from gaia_web.routes import stop


class Resp:
    status_code = 200

    def json(self):
        return {"ok": True, "stopped": True}


class Core:
    def __init__(self):
        self.calls = []

    async def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        return Resp()


@pytest.fixture
def client(monkeypatch):
    core = Core()

    async def get():
        return core
    monkeypatch.setattr(discord_interface, "get_core_client", get)
    app = FastAPI()
    app.include_router(stop.router)
    return TestClient(app), core


def test_stops_a_web_reply(client):
    c, core = client
    r = c.post("/api/sessions/web_0a1b2c3d/abort")
    assert r.status_code == 200 and r.json()["stopped"] is True
    url, body = core.calls[0]
    assert url.endswith("/api/sessions/web_0a1b2c3d/abort") and body == {"requester": {"source": "web"}}


@pytest.mark.parametrize("sid", ["discord_dm_1900000000000000071", "discord_channel_5", "web_xyz", "web_0a1b2c3d9"])
def test_other_sessions_are_not_stopped_from_here(client, sid):
    c, core = client
    assert c.post(f"/api/sessions/{sid}/abort").status_code == 400 and not core.calls
