"""yj81: the reply is the conversation's own turn, and the engine carries the
prompt of the request marked so across a gear shift. Only deliberation marked
its request, so after a shift Core restored a <|think|> deliberation prompt
that no ordinary turn shares past its first line, and reused nothing."""
import types

from gaia_core.cognition.external_voice import ExternalVoice


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def create_chat_completion(self, **kwargs):
        self.kwargs = kwargs
        yield {"choices": [{"delta": {"content": "Okonkwo."}}]}


def _config():
    return types.SimpleNamespace(max_tokens=64, temperature=0.2, top_p=0.9,
                                 constants={"ENFORCE_GENERATION_CONSTRAINTS": False})


def test_the_reply_stream_is_marked_as_the_conversations_turn():
    model = FakeModel()
    voice = ExternalVoice(model=model, model_pool=None, config=_config(),
                          messages=[{"role": "user", "content": "What is my neighbour's heron called?"}],
                          session_id="probe-yj81-0000abcd")
    out = "".join(t for t in voice.stream_response() if isinstance(t, str))
    assert model.kwargs and model.kwargs.get("continuity") is True
    assert "Okonkwo" in out


def test_a_closing_reply_after_tools_is_not_marked():
    model = FakeModel()
    voice = ExternalVoice(model=model, model_pool=None, config=_config(),
                          messages=[{"role": "user", "content": "Tool results: ..."}],
                          session_id="probe-yj81-0000abcd", continuity=False)
    "".join(t for t in voice.stream_response() if isinstance(t, str))
    assert model.kwargs.get("continuity") is False


def test_execution_feedback_builds_its_voice_unmarked():
    import inspect
    from gaia_core.cognition.turn import after
    assert "continuity=False" in inspect.getsource(after.execution_feedback)
