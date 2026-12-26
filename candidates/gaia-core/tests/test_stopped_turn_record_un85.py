"""un85: a turn stopped with !abort was kept in her history as "I'm having
trouble responding right now", which recall and the second mind read as a
failure. A stopped turn is kept as what she had said, marked stopped."""
import pytest

from gaia_core.memory import session_manager as sm_mod
from gaia_core.models import turn_context as tc

SID = "discord_dm_1900000000000000079"


@pytest.fixture
def sm(tmp_path, monkeypatch):
    from gaia_core.config import get_config
    m = sm_mod.SessionManager(get_config())
    monkeypatch.setattr(sm_mod, "SESSIONS_FILE", str(tmp_path / "s.json"), raising=False)
    monkeypatch.setattr(m, "_save_state", lambda: None)
    monkeypatch.setattr(m, "summarize_and_archive", lambda sid: None)
    yield m
    tc.clear_abort(SID)


def _last(m):
    return m.get_history(SID)[-1]["content"]


def test_a_stopped_turn_with_nothing_said_is_kept_as_stopped(sm):
    tc.abort_session(SID)
    sm.add_message(SID, "assistant", "I'm having trouble responding right now. Please try again.")
    assert _last(sm) == "*(stopped before I answered)*"


def test_a_stopped_turn_keeps_what_she_had_said(sm):
    tc.abort_session(SID)
    sm.add_message(SID, "assistant", "The lighthouse was built in\n"
                   "I'm having trouble putting that into words right now — mind asking me again in a moment?")
    assert _last(sm) == "The lighthouse was built in\n*(stopped)*"


def test_an_empty_stopped_turn_is_still_kept(sm):
    tc.abort_session(SID)
    sm.add_message(SID, "assistant", "")
    assert _last(sm) == "*(stopped before I answered)*"


def test_a_turn_not_stopped_is_untouched(sm):
    sm.add_message(SID, "assistant", "I'm having trouble responding right now. Please try again.")
    assert _last(sm) == "I'm having trouble responding right now. Please try again."


def test_another_session_is_untouched(sm):
    tc.abort_session("discord_dm_1900000000000000078")
    try:
        sm.add_message(SID, "assistant", "Beacon.")
        assert _last(sm) == "Beacon."
    finally:
        tc.clear_abort("discord_dm_1900000000000000078")
