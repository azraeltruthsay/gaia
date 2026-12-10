"""gaia-web attaches her pages and drops a page claim when none was sent."""
import asyncio
from types import SimpleNamespace

import pytest

from gaia_common.utils import pages as P
from gaia_web.discord_interface import DiscordInterface


class _Channel:
    def __init__(self):
        self.sent = []

    async def send(self, msg, **kw):
        self.sent.append((msg, kw))


def _msg():
    ch = _Channel()
    return SimpleNamespace(channel=ch, id=None), ch


def test_claim_without_a_page_becomes_an_offer():
    out = DiscordInterface._honest_about_pages("The new page is ready. What first?", page_sent=False)
    assert "page is ready" not in out and "What first?" in out and "write it up" in out
    assert DiscordInterface._honest_about_pages("The new page is ready.", page_sent=True) == "The new page is ready."


def test_page_is_attached_to_the_first_message(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PAGES_DIR", tmp_path)
    rec = P.save_page("discord_dm_1", "Meadow Notes", "# Meadow Notes\n\nbees")
    iface = DiscordInterface.__new__(DiscordInterface)
    m, ch = _msg()
    attached = asyncio.run(iface._send_response(m, "Here it is.", True, pages=[rec]))
    assert attached is True
    (text, kw), = ch.sent
    assert text == "Here it is." and kw["files"][0].filename == "meadow-notes.md"


def test_a_page_outside_the_folder_is_not_attached(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PAGES_DIR", tmp_path / "pages")
    other = tmp_path / "other.md"
    other.write_text("x")
    iface = DiscordInterface.__new__(DiscordInterface)
    m, ch = _msg()
    attached = asyncio.run(iface._send_response(m, "Here.", True, pages=[{"id": "x", "path": str(other)}]))
    assert attached is False and ch.sent == [("Here.", {})]
