"""DM-only campaign entries open only in a conversation that's Azrael's alone,
decided from the session, never from what the model wrote (2026-11-17)."""

from gaia_core.cognition import campaign_scope as cs


class Reg:
    def __init__(self, people):
        self.people = people

    def for_session(self, sid):
        return self.people.get(sid)


def _patch(monkeypatch, people):
    import gaia_common.utils.people as people_mod
    monkeypatch.setattr(people_mod, "PeopleRegistry", lambda: Reg(people))


AZ = {"names": ["Azrael"], "relationship": "who created you"}
NICK = {"names": ["Nick"], "relationship": "Azrael's friend"}


def test_creator_dm_gets_dm_view(monkeypatch):
    _patch(monkeypatch, {"web_9868c2b7": AZ})
    assert cs.scope("worldbuild", {"action": "get"}, "web_9868c2b7")["_dm_view"] is True


def test_friend_and_unknown_do_not(monkeypatch):
    _patch(monkeypatch, {"web_3132edcd": NICK})
    assert cs.scope("worldbuild", {}, "web_3132edcd")["_dm_view"] is False
    assert cs.scope("worldbuild", {}, "web_00000000")["_dm_view"] is False
    assert cs.scope("worldbuild", {}, "")["_dm_view"] is False


def test_model_cannot_grant_itself(monkeypatch):
    _patch(monkeypatch, {})
    out = cs.scope("worldbuild", {"action": "get", "_dm_view": True}, "web_3132edcd")
    assert out["_dm_view"] is False
    assert cs.scope("kanka_get_entity", {"_dm_view": True}, "")["_dm_view"] is False


def test_never_in_a_channel_even_for_azrael(monkeypatch):
    import gaia_common.utils.people as people_mod
    monkeypatch.setattr(people_mod, "is_channel", lambda sid: True)
    _patch(monkeypatch, {"discord_channel_1": AZ})
    assert cs.scope("worldbuild", {}, "discord_channel_1")["_dm_view"] is False


def test_other_tools_untouched():
    p = {"action": "read", "_dm_view": True}
    assert cs.scope("file", p, "x") == p


def test_reads_turn_session_when_none_given(monkeypatch):
    from gaia_core.models import turn_context
    _patch(monkeypatch, {"web_9868c2b7": AZ})
    turn_context.set_turn("web_9868c2b7", "t")
    try:
        assert cs.scope("worldbuild", {})["_dm_view"] is True
    finally:
        turn_context.clear_turn()
    assert cs.scope("worldbuild", {})["_dm_view"] is False


def _names(monkeypatch, names):
    import time
    hashes = frozenset(cs._name_hash(n) for n in names)
    monkeypatch.setattr(cs, "_names_cache", {"at": time.time(), "hashes": hashes,
                                             "max_words": max(len(n.split()) for n in names)})


def test_campaign_names_found_by_hash(monkeypatch):
    _names(monkeypatch, ["Varrowmere", "Dusk in Varrowmere", "Brennmark"])
    assert cs.campaign_names_in("Can you look up Varrowmere in the Kanka campaign?") == ["Kanka", "Varrowmere"]
    assert cs.campaign_names_in("What happens at Dusk in Varrowmere?") == ["Dusk", "Varrowmere"]
    assert cs.campaign_names_in("Who rules Brennmark's capital?") == ["Brennmark"]


def test_ordinary_words_are_not_campaign_names(monkeypatch):
    _names(monkeypatch, ["Varrowmere"])
    assert cs.campaign_names_in("What's the capital of Australia?") == []
    assert cs.campaign_names_in("") == []


def test_no_campaign_reachable_means_no_names(monkeypatch):
    import time
    monkeypatch.setattr(cs, "_names_cache", {"at": time.time(), "hashes": frozenset(), "max_words": 1})
    assert cs.campaign_names_in("Tell me about Varrowmere") == []


def test_own_names_keep_campaign_names_off_the_web(monkeypatch):
    from gaia_core.cognition.nlu.intent_detection import is_own_name
    _names(monkeypatch, ["Varrowmere"])
    own = cs.campaign_names_in("look up Varrowmere in the Kanka campaign")
    assert is_own_name("Varrowmere", own) and is_own_name("Kanka campaign", own)


def test_entries_as_written_longest_first(monkeypatch):
    _names(monkeypatch, ["Varrowmere", "Dusk in Varrowmere", "Brennmark"])
    assert cs.campaign_entries_in("What happens at Dusk in Varrowmere?") == ["Dusk in Varrowmere"]
    assert cs.campaign_entries_in("What is Varrowmere, in the campaign?") == ["Varrowmere"]
    assert cs.campaign_entries_in("Is Varrowmere in Brennmark's south?") == ["Varrowmere", "Brennmark"]
    assert cs.campaign_entries_in("what is the weather") == []


def test_change_requests_go_to_routing():
    assert cs.asks_for_change("Add to Varrowmere's entry that the lords meet at dusk")
    assert cs.asks_for_change("Can you make a note about Brennmark")
    assert not cs.asks_for_change("What is Varrowmere?")


class FakeModel:
    def __init__(self, reply):
        self.reply = reply

    def create_chat_completion(self, **kw):
        self.kw = kw
        return {"choices": [{"message": {"content": self.reply}}]}


def test_change_params_from_a_narrow_answer():
    m = FakeModel('```json\n{"entity": "varrowmere", "append_entry": "The Lords of Brennmark meet at dusk."}\n```')
    p = cs.change_params(m, "add to Varrowmere's entry that the Lords meet at dusk", ["Varrowmere", "Brennmark"])
    assert p == {"action": "update", "entity": "Varrowmere", "append_entry": "The Lords of Brennmark meet at dusk."}
    assert "Varrowmere, Brennmark" in m.kw["messages"][0]["content"]


def test_change_params_rejects_an_entry_not_named_or_no_text():
    assert cs.change_params(FakeModel('{"entity": "Oakhaven", "append_entry": "x"}'), "r", ["Varrowmere"]) is None
    assert cs.change_params(FakeModel('{"entity": "Varrowmere", "append_entry": ""}'), "r", ["Varrowmere"]) is None
    assert cs.change_params(FakeModel("I can't"), "r", ["Varrowmere"]) is None


def test_a_stale_cache_is_served_while_it_refreshes(monkeypatch):
    """rdq1.7: the fetch (~20 s) never runs on the turn once names are known."""
    import threading
    import time
    gate = threading.Event()
    calls = []

    def slow_fetch():
        calls.append(1)
        gate.wait(5)
    monkeypatch.setattr(cs, "_fetch", slow_fetch)
    monkeypatch.setattr(cs, "_refresher", None)
    monkeypatch.setattr(cs, "_names_cache", {"at": time.time() - cs.NAME_TTL_S - 1,
                                             "hashes": frozenset({cs._name_hash("Varrowmere")}), "max_words": 1})
    t = time.perf_counter()
    assert cs.campaign_names_in("look up Varrowmere in the Kanka campaign") == ["Kanka", "Varrowmere"]
    assert time.perf_counter() - t < 1
    cs.campaign_names_in("Tell me about Varrowmere")
    gate.set()
    cs._refresher.join(2)
    assert calls == [1]   # one refresh, not one per turn


def test_before_the_first_fill_only_a_kanka_message_waits(monkeypatch):
    import time
    def fetch():
        time.sleep(0.3)
        cs._names_cache.update(at=time.time(), hashes=frozenset({cs._name_hash("Varrowmere")}), max_words=1)
    monkeypatch.setattr(cs, "_fetch", fetch)
    monkeypatch.setattr(cs, "_refresher", None)
    monkeypatch.setattr(cs, "_names_cache", {"at": 0.0, "hashes": frozenset(), "max_words": 1})
    t = time.perf_counter()
    assert cs.campaign_names_in("Tell me about Varrowmere") == []
    assert time.perf_counter() - t < 0.2
    cs._refresher.join(2)
    monkeypatch.setattr(cs, "_names_cache", {"at": 0.0, "hashes": frozenset(), "max_words": 1})
    monkeypatch.setattr(cs, "_refresher", None)
    assert cs.campaign_names_in("look up Varrowmere in the Kanka campaign") == ["Kanka", "Varrowmere"]


def test_a_signed_cli_turn_gets_dm_view_and_an_unsigned_one_loses_it(monkeypatch):
    """6lz7: a gaia CLI turn signed with the operator's key is his alone (a
    terminal has no audience); the signature decides, per turn."""
    from gaia_core.utils import cli_auth
    _patch(monkeypatch, {})
    cli_auth.note_turn("cli-test-6lz7", True)
    assert cs.scope("worldbuild", {}, "cli-test-6lz7")["_dm_view"] is True
    cli_auth.note_turn("cli-test-6lz7", False)
    assert cs.scope("worldbuild", {}, "cli-test-6lz7")["_dm_view"] is False
    assert cs.scope("worldbuild", {}, "cli-never-signed")["_dm_view"] is False
