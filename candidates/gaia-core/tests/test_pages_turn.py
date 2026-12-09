"""turn/pages.py: a page is written and sent, sent again on request, never on automatic turns."""
from types import SimpleNamespace

import pytest

from gaia_common.utils import pages as P
from gaia_core.cognition.turn import pages as T

BRIEF = ("Next steps, roughly.\n\nDesign:\nSystem Design - what starting buildings could a tutorial have? "
         "Tree, flowers, bees. What relationships can three have? Zones of influence or conveyors?\n"
         "Level Design - how do we arrange the starting zone?\nArt Guidelines - 16x16 or 32x32 tiles? "
         "Tilemaps or hand-made levels?\nWorld Design - which faction does the player meet first? " + "x" * 900)


class _Session:
    def __init__(self):
        self.added = []

    def add_message(self, sid, role, text):
        self.added.append((sid, role, text))


class _Pool:
    def __init__(self, text):
        self.text, self.calls = text, []

    def release_model(self, name):
        pass

    def forward_to_model(self, name, **kw):
        self.calls.append((name, kw))
        return {"choices": [{"message": {"content": self.text}}]}


def _agent(text="# Meadow Builder: Early Game\n\n## Starting buildings\n" + "- Oak tree feeds the bees.\n" * 20):
    return SimpleNamespace(session_manager=_Session(), model_pool=_Pool(text),
                           config=SimpleNamespace(temperature=0.7, top_p=0.9),
                           _resolve_adapter=lambda name: None)


def _run(gen):
    events = []
    try:
        while True:
            events.append(next(gen))
    except StopIteration as stop:
        return events, stop.value


@pytest.fixture(autouse=True)
def _pages_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PAGES_DIR", tmp_path)


@pytest.mark.parametrize("text,kind", [
    ("Can you put all of this into a doc?", "write"),
    ("could you write up a design doc for the early game", "write"),
    ("Make a page for the tutorial ideas", "write"),
    (BRIEF, "write"),
    ("Where can I find the new page?", "resend"),
    ("can you send the doc again", "resend"),
    ("That adds a nice layer of antagonism.", ""),
    ("What page of the manual covers bees?", ""),
])
def test_wanted(text, kind):
    assert T.wanted(text, "discord_channel_7", "discord") == kind


def test_never_on_automatic_turns():
    assert T.wanted("Make a page for this", "gaia_heartbeat_session", "heartbeat") == ""


def test_writes_saves_and_sends_a_page_on_discord():
    agent = _agent()
    built = []
    events, done = _run(T.handle(agent, object(), BRIEF, "discord_channel_7", "discord", {},
                                 build=lambda p, **kw: built.append(kw) or [{"role": "user", "content": "x"}],
                                 selected_model_name="core"))
    assert done is True and built[0]["task_instruction_key"] == "write_page"
    page = next(e for e in events if e["type"] == "page")["value"]
    assert page["title"] == "Meadow Builder: Early Game" and page["filename"] == "meadow-builder-early-game.md"
    assert "(attached)" in next(e for e in events if e["type"] == "token")["value"]
    assert P.latest_page("discord_channel_7")["id"] == page["id"]
    assert "[Page attached: meadow-builder-early-game.md]" in agent.session_manager.added[-1][2]


def test_on_the_web_the_page_is_the_reply():
    events, done = _run(T.handle(_agent(), object(), "Make a page for the tutorial ideas", "web_1", "web", {},
                                 build=lambda p, **kw: [], selected_model_name="core"))
    assert done and not any(e["type"] == "page" for e in events)
    assert "## Starting buildings" in events[0]["value"]


def test_too_short_falls_back_to_a_normal_turn():
    events, done = _run(T.handle(_agent("# Hi\nok"), object(), "Make a page for this", "discord_channel_7",
                                 "discord", {}, build=lambda p, **kw: [], selected_model_name="core"))
    assert done is False and events == []


def test_resend_sends_the_latest_or_says_there_is_none():
    agent = _agent()
    events, done = _run(T.handle(agent, object(), "Where can I find the new page?", "discord_channel_8",
                                 "discord", {}, build=None, selected_model_name="core"))
    assert done and "haven't written a page" in events[0]["value"]
    rec = P.save_page("discord_channel_8", "Tutorial Zone", "# Tutorial Zone\n\nbody")
    events, done = _run(T.handle(agent, object(), "Where can I find the new page?", "discord_channel_8",
                                 "discord", {}, build=None, selected_model_name="core"))
    assert events[0] == {"type": "page", "value": {k: rec[k] for k in ("id", "title", "filename", "path")}}
    assert "Tutorial Zone" in events[1]["value"] and agent.model_pool.calls == []
