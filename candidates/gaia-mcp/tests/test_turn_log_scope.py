"""Her turn log holds every conversation: only the operator or her own work reads it."""
from gaia_mcp import tools


def _turns(speaker, monkeypatch):
    called = []
    from gaia_common.utils import turn_review
    monkeypatch.setattr(turn_review, "review_turns", lambda *a, **k: called.append(k) or {"text": "t1", "turns": 1})
    token = tools._CALL_SPEAKER.set(speaker)
    try:
        return tools._introspect_turns_impl({}), called
    finally:
        tools._CALL_SPEAKER.reset(token)


def test_someone_else_doesnt_get_the_turn_log(monkeypatch):
    out, called = _turns({"who": "Pell", "id": "discord:190000000000000091"}, monkeypatch)
    assert not called and "other people's conversations" in out["text"]


def test_the_operator_and_her_own_work_do(monkeypatch):
    for sp in ({"who": "Azrael", "operator": True}, {"background": True}, None):
        out, called = _turns(sp, monkeypatch)
        assert called and out["text"] == "t1"
