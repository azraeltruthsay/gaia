"""yj81.1: !abort asks gaia-core to stop her reply, naming who asked."""
import asyncio

from gaia_web.discord_interface import stop_reply


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body or {}

    def json(self):
        return self._body


class Client:
    def __init__(self, resp=None, fail=False):
        self.resp, self.fail, self.calls = resp, fail, []

    async def post(self, url, json=None, timeout=None):
        self.calls.append((url, json))
        if self.fail:
            raise OSError("down")
        return self.resp


def _run(client, sid="discord_dm_1900000000000000071"):
    return asyncio.run(stop_reply(client, "http://core", sid, 1900000000000000071))


def test_stops_and_names_the_asker():
    c = Client(Resp(200, {"stopped": True}))
    assert _run(c) == "Stopped."
    url, body = c.calls[0]
    assert url == "http://core/api/sessions/discord_dm_1900000000000000071/abort"
    assert body == {"requester": {"source": "discord", "user_id": "1900000000000000071"}}


def test_the_other_answers():
    assert _run(Client(Resp(200, {"stopped": False}))).startswith("I'm not writing")
    assert _run(Client(Resp(403))).startswith("Only the person")
    assert _run(Client(Resp(500))) == "I couldn't stop just now."
    assert _run(Client(fail=True)).startswith("I couldn't reach")
