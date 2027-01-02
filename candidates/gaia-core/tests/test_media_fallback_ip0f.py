"""ip0f: a picture turn that fails doesn't go to the cloud as if it were seen."""
import pytest

from gaia_core.models import media_parts as mp
from gaia_core.models._model_pool_impl import ModelPool
from gaia_core.models.groq_model import GroqAPIModel

B64 = "data:audio/wav;base64," + "QUJD" * 50
MSGS = [{"role": "system", "content": "You are GAIA."},
        {"role": "user", "content": [{"type": "text", "text": "What is in this?"},
                                     {"type": "image_url", "image_url": {"url": "/shared/x.svg"}},
                                     {"type": "audio_url", "audio_url": {"url": B64}}]}]


def test_text_of_keeps_text_and_notes_media():
    assert mp.text_of(MSGS[1]["content"]) == f"What is in this?\n{mp.IMAGE_NOTE}\n{mp.AUDIO_NOTE}"
    assert mp.text_of("plain") == "plain" and mp.text_of(None) == ""


def test_without_media():
    out, n = mp.without_media(MSGS)
    assert n == 2 and out[0] is MSGS[0] and isinstance(out[1]["content"], str)
    assert "QUJD" not in out[1]["content"] and MSGS[1]["content"][1]["type"] == "image_url"
    assert mp.has_media(MSGS) and not mp.has_media(out)


@pytest.mark.parametrize("err,media", [
    ("vLLM request failed (500): gaia_cpp.generate_json failed in child: RuntimeError: media 0: "
     "not a supported image or audio file", True),
    ("vLLM request failed (500)", False),
    ("vLLM request to http://x failed after 3 attempts", False),
])
def test_media_error(err, media):
    assert mp.media_error(RuntimeError(err)) is media


def test_groq_gets_no_media():
    g = GroqAPIModel.__new__(GroqAPIModel)
    clean = g._sanitize_messages(MSGS)
    user = clean[-1]["content"]
    assert "QUJD" not in user and "image_url" not in user
    assert mp.IMAGE_NOTE in user and mp.AUDIO_NOTE in user


class _Core:
    def __init__(self, fail_with_media=True, fail_always=False):
        self.calls = []
        self.fail_with_media, self.fail_always = fail_with_media, fail_always

    def create_chat_completion(self, messages, **kw):
        self.calls.append(messages)
        if self.fail_always or (self.fail_with_media and mp.has_media(messages)):
            raise RuntimeError("vLLM request failed (500): media 0: not a supported image or audio file")
        return {"choices": [{"message": {"content": "core answered"}}]}


class _Cloud(_Core):
    def create_chat_completion(self, messages, **kw):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": "cloud answered"}}]}


def _pool(core, cloud):
    p = ModelPool.__new__(ModelPool)
    import threading
    p.models = {"core": core, "groq_fallback": cloud}
    p.model_status = {}
    p._fallback_local = threading.local()
    p._resolve_model_name_for_role = lambda role: role
    p.set_status = lambda *a, **k: None
    p.release_model = lambda *a, **k: None
    p.ensure_model_loaded = lambda n: False
    p._tee_to_generation_log = lambda result, name, role: result
    return p


def test_core_answers_without_the_file_it_couldnt_open():
    core, cloud = _Core(), _Cloud()
    out = _pool(core, cloud).forward_to_model("core", MSGS)
    assert out["choices"][0]["message"]["content"] == "core answered"
    assert len(core.calls) == 2 and not mp.has_media(core.calls[1]) and cloud.calls == []


def test_if_core_still_fails_the_cloud_gets_the_notes_not_the_media():
    core, cloud = _Core(fail_always=True), _Cloud()
    out = _pool(core, cloud).forward_to_model("core", MSGS)
    assert out["choices"][0]["message"]["content"] == "cloud answered"
    assert not mp.has_media(cloud.calls[0]) and mp.IMAGE_NOTE in cloud.calls[0][1]["content"]
