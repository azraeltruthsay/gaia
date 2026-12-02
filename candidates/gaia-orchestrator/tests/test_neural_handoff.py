"""gqqd: each gear shift records how its Neural Handoff went, so a failure
is visible (it failed silently for three weeks on gaia_cpp)."""
from gaia_orchestrator.consciousness_matrix import ConsciousnessMatrix, TierState


def _note(captured, replayed):
    st = TierState(tier="core")
    result = {"ok": True}
    ConsciousnessMatrix._note_handoff(st, captured, result, replayed)
    return st, result


def test_replayed():
    st, result = _note({"prefix_tokens": 640, "prefix_text": "..."}, "replayed")
    assert result["neural_handoff"] == "replayed"
    assert st.last_handoff["result"] == "replayed" and st.last_handoff["tokens"] == 640


def test_capture_failed_is_recorded():
    st, _ = _note(None, "")
    assert st.last_handoff["result"] == "capture_failed"


def test_nothing_held_is_not_a_failure():
    st, _ = _note({}, "")
    assert st.last_handoff["result"] == "nothing_held"


def test_replay_failed_is_recorded():
    st, _ = _note({"prefix_tokens": 10, "prefix_text": "x"}, "replay_failed")
    assert st.last_handoff["result"] == "replay_failed"


def test_matrix_shows_it():
    st, _ = _note(None, "")
    assert st.to_dict()["last_handoff"]["result"] == "capture_failed"


def test_torch_target_keeping_its_own_prefix_is_not_a_failure():
    st, _ = _note({"prefix_tokens": 90, "prefix_text": "<|im_start|>..."}, "own_prefix")
    assert st.last_handoff["result"] == "own_prefix"
