"""A message she starts herself can carry her drawing (2027-01-02)."""
import asyncio
import types

import gaia_web.discord_interface as di


class _Ch:
    def __init__(self):
        self.sent = []

    async def send(self, msg, **kw):
        self.sent.append((msg, [f.filename for f in kw.get("files", [])]))


def test_a_drawing_is_attached_to_the_first_message(tmp_path, monkeypatch):
    sk = tmp_path / "sketches"
    sk.mkdir()
    (sk / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    (tmp_path / "secret.txt").write_text("no")
    monkeypatch.setattr("gaia_common.utils.pages.SKETCHES_DIR", sk)
    ch = _Ch()
    bot = types.SimpleNamespace(is_ready=lambda: True, get_channel=lambda cid: ch)
    monkeypatch.setattr(di, "_bot", bot)

    async def run(coro, timeout=30.0):
        return await coro
    monkeypatch.setattr(di, "_await_on_bot_loop", run)
    ok = asyncio.run(di.send_to_channel("42", "Here's what my tool made.", pages=[
        {"path": str(sk / "a.png"), "filename": "a.png"}, {"path": str(tmp_path / "secret.txt")}]))
    assert ok and ch.sent == [("Here's what my tool made.", ["a.png"])]
