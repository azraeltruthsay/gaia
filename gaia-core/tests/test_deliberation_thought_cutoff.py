"""2026-11-30: deep focus spent all 3072 tokens thinking (answer 0 chars) and
the turn started over for another 140 s. A thought cut off at the budget is
now answered from, in one more call with thinking off."""
from gaia_core.cognition.deliberation import deliberate


class _Pool:
    def __init__(self, second):
        self.calls, self.second = [], second

    def acquire_model(self, role):
        return object()

    def release_model(self, role):
        pass

    def forward_to_model(self, role, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            return {"choices": [{"message": {"content": "",
                                             "reasoning_content": "The doctor watches. " * 50 + "So the answer is"}}]}
        if isinstance(self.second, Exception):
            raise self.second
        return {"choices": [{"message": {"content": self.second}}]}


def _run(pool):
    msgs = [{"role": "system", "content": "You are GAIA."},
            {"role": "user", "content": "Describe your self repair system."}]
    return deliberate("Describe your self repair system.", msgs, pool, model_role="prime",
                      persist=False, offer_tools=False, native_thinking=True)


def test_cut_off_thought_is_answered_from():
    pool = _Pool("gaia-doctor watches every service and restarts what fails.")
    r = _run(pool)
    assert r.final_response.startswith("gaia-doctor watches")
    assert not r.fallback_used
    assert len(pool.calls) == 2
    second = pool.calls[1]
    assert "chat_template_kwargs" not in second  # thinking off
    assert "adapter_name" not in second
    assert "So the answer is" in second["messages"][0]["content"]
    assert second["messages"][-1]["content"] == "Describe your self repair system."


def test_answer_call_failing_still_falls_back():
    r = _run(_Pool(RuntimeError("engine down")))
    assert r.final_response == "" and r.fallback_used


def test_finished_thought_makes_one_call():
    class _Done(_Pool):
        def forward_to_model(self, role, **kw):
            self.calls.append(kw)
            return {"choices": [{"message": {"content": "Done.", "reasoning_content": "short"}}]}
    pool = _Done(None)
    assert _run(pool).final_response == "Done."
    assert len(pool.calls) == 1


def test_a_drill_deliberation_goes_to_the_drill_archive(tmp_path, monkeypatch):
    """2nzm: drill turns stay out of her journal."""
    from gaia_core.cognition import deliberation as d
    import pathlib
    real = pathlib.Path

    class P(type(real())):
        def __new__(cls, *a):
            a = tuple(str(x).replace("/shared/simon_says", str(tmp_path)) for x in a)
            return real.__new__(cls, *a)
    monkeypatch.setattr(pathlib, "Path", P)
    monkeypatch.setattr(d, "_j", None)  # writing to her journal would raise
    rid = d._persist_deliberation(user_input="x", thinking="", final_response="y", raw_output="y",
                                  voice_evidence={}, forbidden_hits=[], elapsed_ms=1.0,
                                  user_message_id=None, session_id="simon-r-nova-forged", fallback_used=False)
    assert rid.startswith("drill-")
    assert (tmp_path / "journals" / "simon-r-nova-forged.md").exists()


class _Cut(_Pool):
    """The thought finished but left too little for the answer (2026-12-06)."""
    def forward_to_model(self, role, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            return {"choices": [{"message": {"content": "The modules work together",
                                             "reasoning_content": "Long thought. " * 40},
                                 "finish_reason": "length"}]}
        if isinstance(self.second, Exception):
            raise self.second
        return {"choices": [{"message": {"content": self.second}, "finish_reason": "stop"}]}


def test_answer_cut_off_after_a_thought_is_answered_again():
    pool = _Cut("The palace record settles it; neither mind outranks it.")
    assert _run(pool).final_response.startswith("The palace record")
    assert len(pool.calls) == 2 and "chat_template_kwargs" not in pool.calls[1]


def test_cut_off_answer_kept_when_answering_again_fails():
    assert _run(_Cut(RuntimeError("engine down"))).final_response.startswith("The modules work together")
