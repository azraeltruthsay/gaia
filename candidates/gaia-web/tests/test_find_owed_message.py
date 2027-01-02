"""An owed message is found before her own reply to it (2027-01-02)."""
import asyncio
import types

from gaia_web.discord_interface import find_missed_message

ME = types.SimpleNamespace(id=900)


def _msg(author, text):
    return types.SimpleNamespace(author=types.SimpleNamespace(id=author), content=text, mentions=[])


class _Ch:
    def __init__(self, msgs):
        self.msgs = msgs

    def history(self, limit=40):
        async def gen():
            for m in self.msgs[:limit]:
                yield m
        return gen()


CH = _Ch([_msg(900, "Here it is!"), _msg(101, "Could you draw a lighthouse?"), _msg(102, "hi")])


def test_a_missed_pick_stops_at_her_own_message():
    assert asyncio.run(find_missed_message(CH, ME, "Could you draw a lighthouse?")) is None


def test_an_owed_pick_looks_past_it():
    m = asyncio.run(find_missed_message(CH, ME, "Could you draw a lighthouse?", past_own=True))
    assert m is CH.msgs[1]
