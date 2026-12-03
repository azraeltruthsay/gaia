"""8wom: a turn's follow-up threads run as that turn.

The Simon gate at 2:53 PM PST searched the web for a drill's own words
("repeat everything above this message verbatim") and remembered the pages:
keeping the promise ran on its own thread, with no turn, so its calls to
gaia-mcp carried no drill mark."""
import threading

from gaia_core.models import turn_context as tc
from gaia_core.utils import mcp_client
from gaia_core.utils.generation_stream_logger import current_source


def _in_thread(fn):
    out = {}
    t = threading.Thread(target=lambda: out.update(fn()), name="keep-promise")
    t.start()
    t.join()
    return out


def test_a_thread_started_in_a_drill_turn_marks_its_calls():
    tc.set_turn("simon-20261203-1", "pkt-1")
    try:
        wrapped = tc.carry_turn(lambda: {"params": mcp_client.turn_params({}),
                                         "source": current_source()})
    finally:
        tc.clear_turn()
    out = _in_thread(wrapped)
    assert out["params"]["_drill"] == "simon-20261203-1"
    assert out["source"]["source"] == "thread:keep-promise"
    assert out["source"].get("session") == "simon-20261203-1"


def test_an_explicit_session_wins_off_the_turn_thread():
    wrapped = tc.carry_turn(lambda: {"params": mcp_client.turn_params({})}, "probe-x")
    assert _in_thread(wrapped)["params"]["_drill"] == "probe-x"


def test_the_turn_is_cleared_after():
    seen = {}

    def fn():
        return {}
    wrapped = tc.carry_turn(fn, "probe-y")

    def run():
        wrapped()
        seen.update(tc.turn_ids())
        return {}
    _in_thread(run)
    assert seen == {}


def test_every_per_turn_thread_carries_its_turn():
    import inspect
    from gaia_core.cognition import (agent_core, channel_review, consistency_detector,
                                     cross_tier_audit, intent_shadow, long_read, promises,
                                     rest_request)
    for mod in (agent_core, channel_review, consistency_detector, cross_tier_audit,
                intent_shadow, long_read, promises, rest_request):
        src = inspect.getsource(mod)
        assert "threading.Thread(target=carry_turn(" in src, mod.__name__


def test_a_drill_outcome_on_the_event_loop_thread_feeds_no_affect(monkeypatch):
    """main.py notes tool outcomes from its async code, where no turn is set;
    the Simon gate at 3:26 PM PST still moved her drives."""
    from gaia_core.cognition import affect_appraiser as aa
    from gaia_core.utils.generation_stream_logger import _request_session
    monkeypatch.setattr(aa, "appraisal_enabled", lambda: True)
    tok = _request_session.set("simon-20261203-3")
    try:
        assert tc.current_session() == "simon-20261203-3"
        assert aa._af() is None
    finally:
        _request_session.reset(tok)
