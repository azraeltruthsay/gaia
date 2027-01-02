"""A reply overtaken by the person's next message is set aside, and that
message answers both (2027-01-02)."""
import json
import time

import pytest

from gaia_core.cognition import superseded as sup


def _packet(user="11", sid="discord_channel_5", source="discord", catch_up=False):
    return {"header": {"session_id": sid, "output_routing": {
        "source_destination": source, "addressed_to_gaia": False,
        "primary": {"user_id": user, "metadata": {"catch_up": catch_up}}}}}


def _c(kind, **kw):
    return json.dumps({"type": kind, **kw}) + "\n"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("SUPERSEDE_OVERTAKEN_REPLY", raising=False)
    sup._waiting.clear()
    sup._takes_over.clear()


def test_the_same_persons_next_message_sets_the_draft_aside_and_answers_both():
    first = _packet()
    t0 = time.time()
    nxt = sup.arrive(_packet())                  # Pim writes again while she answers
    gate = sup.Gate(first, t0)
    out = [o for c in (_c("token", value="Where do you want to pick up?"), _c("flush"),
                       _c("token", value="trace"), _c("flush"), _c("packet", value={}))
           for o in gate.passes(c)]
    assert gate.aside
    assert [json.loads(o)["type"] for o in out] == ["token", "retract", "packet"]
    assert sup.start(nxt, "discord_channel_5")   # that turn answers both
    assert not sup._waiting


def test_someone_elses_message_or_an_earlier_one_doesnt():
    t0 = time.time()
    sup.arrive(_packet(user="22"))               # Tova, not Pim
    gate = sup.Gate(_packet(), t0)
    assert gate.passes(_c("flush")) == [_c("flush")] and not gate.aside
    sup._waiting.clear()
    old = sup.arrive(_packet())
    sup._waiting["discord_channel_5"][0]["at"] = t0 - 5   # waiting before this turn began
    gate = sup.Gate(_packet(), t0)
    assert not gate.aside and gate.passes(_c("flush")) == [_c("flush")]
    assert not sup.start(old, "discord_channel_5")


def test_only_the_first_flush_is_judged_and_a_picture_is_never_held():
    t0 = time.time()
    gate = sup.Gate(_packet(), t0)
    gate.passes(_c("flush"))                     # she has spoken
    sup.arrive(_packet())
    assert gate.passes(_c("flush")) == [_c("flush")] and not gate.aside
    gate = sup.Gate(_packet(), t0)
    gate.passes(_c("page", value={"path": "/shared/sketches/a.png"}))
    assert gate.passes(_c("flush")) == [_c("flush")] and not gate.aside


def test_web_catch_up_and_the_off_switch_never_overtake(monkeypatch):
    assert sup.arrive(_packet(source="web", sid="web_x")) is None
    assert sup.arrive(_packet(catch_up=True)) is None
    monkeypatch.setenv("SUPERSEDE_OVERTAKEN_REPLY", "0")
    assert sup.arrive(_packet()) is None
    monkeypatch.delenv("SUPERSEDE_OVERTAKEN_REPLY")
    sup.arrive(_packet())
    monkeypatch.setenv("SUPERSEDE_OVERTAKEN_REPLY", "0")
    assert not sup.Gate(_packet(), 0).passes(_c("flush")) == ['{"type": "retract"}\n']


class _SM:
    def __init__(self, history):
        self.h, self.saved = history, 0

    def get_history(self, sid):
        return self.h

    def _save_state(self):
        self.saved += 1


def test_set_aside_takes_out_only_her_unsent_replies():
    sm = _SM([{"role": "user", "content": "before"}, {"role": "assistant", "content": "earlier reply"},
              {"role": "user", "content": "Pim: thanks for running with it"},
              {"role": "assistant", "content": "Where do you want to pick up?"},
              {"role": "assistant", "content": "[Second mind] ..."}])
    assert sup.set_aside(sm, "s", 2) == 2 and sm.saved == 1
    assert [m["content"] for m in sm.h] == ["before", "earlier reply", "Pim: thanks for running with it"]
    assert sup.set_aside(sm, "s", 3) == 0 and sm.saved == 1
