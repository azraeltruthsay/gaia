"""yj81.1: !abort stops her reply on that session only, and only for the
person whose turn it is or the operator. Names and ids are made up."""
import pytest

from gaia_core.cognition import stop_turn
from gaia_core.models import turn_context as tc

DM = "discord_dm_1900000000000000071"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("GAIA_OPERATOR_DISCORD_ID", "1900000000000000001")
    tc._aborted.clear()
    tc._speakers.clear()
    yield
    tc._aborted.clear()
    tc._speakers.clear()


def _who(uid):
    return {"source": "discord", "user_id": uid}


def test_who_may_stop_a_reply():
    assert stop_turn.may_stop(DM, _who("1900000000000000071"))[0]        # their own DM
    assert not stop_turn.may_stop(DM, _who("1900000000000000072"))[0]    # someone else
    assert stop_turn.may_stop(DM, _who("1900000000000000001"))[0]        # the operator
    tc.set_speaker("channel_55", {"id": "discord:1900000000000000073"})
    assert stop_turn.may_stop("channel_55", _who("1900000000000000073"))[0]   # their turn
    assert not stop_turn.may_stop("channel_55", _who("1900000000000000074"))[0]
    assert not stop_turn.may_stop(DM, {})[0]


def test_stop_flags_the_turn_and_aborts_by_session(monkeypatch):
    calls = []
    monkeypatch.setattr(stop_turn, "_abort_engine",
                        lambda base, sid: calls.append((base, sid)) or {"ok": True, "aborted": "8092" in base})
    out = stop_turn.stop(DM, turn_in_flight=True)
    assert out["stopped"] and tc.aborted(DM) and not tc.aborted("discord_dm_2")
    assert sorted(s for _, s in calls) == [DM, DM]


def test_with_no_turn_running_nothing_lingers(monkeypatch):
    monkeypatch.setattr(stop_turn, "_abort_engine", lambda base, sid: {"ok": True, "aborted": False})
    out = stop_turn.stop(DM, turn_in_flight=False)
    assert not out["stopped"] and not tc.aborted(DM)


def test_a_stopped_turn_starts_no_generation():
    from gaia_core.models import vllm_remote_model as vm
    m = vm.VLLMRemoteModel.__new__(vm.VLLMRemoteModel)
    m.endpoint = "http://nowhere.invalid"

    class NoNet:
        def post(self, *a, **k):
            raise AssertionError("a stopped turn reached the engine")
    m._session = NoNet()
    tc.abort_session(DM)
    out = m._post("/v1/chat/completions", {"session_id": DM, "messages": []})
    assert out["choices"][0]["finish_reason"] == "abort"
    assert list(m._stream_chat({"session_id": DM})) == []
    tc.clear_abort(DM)
    assert not vm._stopped({"session_id": DM})


def test_a_stopped_turn_doesnt_try_the_next_mind():
    import logging
    from gaia_core.cognition.agent_core import AgentCore
    a = AgentCore.__new__(AgentCore)
    a.logger = logging.getLogger("t")

    class Pool:
        @property
        def models(self):
            raise AssertionError("escalated a stopped turn")
    a.model_pool = Pool()
    tc.set_turn(DM, "t1")
    tc.abort_session(DM)
    try:
        assert a._escalate_slim_response("core", [{"role": "user", "content": "hi"}], 64) == ""
    finally:
        tc.clear_turn()
