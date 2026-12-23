"""jtwf: the second mind with its observer in standby (503) skips the check
quietly: no wake, no retries, and never a doubt because nobody could answer."""
import json
from types import SimpleNamespace

from gaia_core.cognition import second_mind as sm
from gaia_core.models.vllm_remote_model import waking_allowed


def _review(tmp_path, monkeypatch, generate, question="What are you running on?", reply="An Intel Xeon CPU."):
    log = tmp_path / "o" / "log.jsonl"
    monkeypatch.setattr(sm, "LOG_PATH", str(log))
    return sm.review(question, reply, "", generate, "prime", "s"), log


def test_a_standby_observer_is_skipped_not_doubted(tmp_path, monkeypatch):
    def standby(p):
        raise RuntimeError("model not loaded (503); background work doesn't wake her")
    said, log = _review(tmp_path, monkeypatch, standby)
    assert said == ""
    assert json.loads(log.read_text())["verdict"] == "skipped_unavailable"


def test_an_observer_lost_mid_check_says_nothing(tmp_path, monkeypatch):
    calls = []

    def first_then_gone(p):
        calls.append(p)
        if len(calls) == 1:
            return "unknown"
        raise RuntimeError("Cannot reach vLLM server at http://prime after 3 attempts.")
    said, log = _review(tmp_path, monkeypatch, first_then_gone)
    assert said == "" and len(calls) >= 2
    assert json.loads(log.read_text())["verdict"] == "skipped_unavailable"


def test_other_failures_are_still_errors():
    assert not sm.observer_unavailable(ValueError("bad json in reply"))
    assert sm.observer_unavailable(RuntimeError("no model loaded — engine is in standby"))


def test_the_check_after_a_turn_never_wakes_her(tmp_path, monkeypatch):
    from gaia_core.main import _second_mind_followup
    monkeypatch.setattr(sm, "LOG_PATH", str(tmp_path / "log.jsonl"))
    seen = []

    class StandbyPrime:
        def create_chat_completion(self, **kw):
            seen.append(waking_allowed())
            raise RuntimeError("model not loaded (503); background work doesn't wake her")

    agent = SimpleNamespace(_is_prime_available=False,
                            model_pool=SimpleNamespace(models={"prime": StandbyPrime()}))
    said = _second_mind_followup(agent, "What are you running on?", "An Intel Xeon CPU.", "", "s", False, False)
    assert said == "" and seen == [False]
    assert waking_allowed()  # the scope ends with the check
