"""A test's model reply never reaches Mission Control's live generation view:
the ecnc test's fake "It is Wednesday, October 28." showed there as hers each
time the suite ran (2026-12-06)."""
from unittest.mock import patch

from gaia_core.models.vllm_remote_model import VLLMRemoteModel
from gaia_core.utils import generation_stream_logger as gsl


def test_the_live_view_is_scratch_in_tests(tmp_path):
    assert not gsl.get_logger()._path.startswith("/logs")
    m = VLLMRemoteModel({"endpoint": "http://engine:8092", "path": "core"})
    m._resolve_model_field = lambda: "core"
    reply = {"choices": [{"message": {"content": "a test reply"}, "finish_reason": "stop"}]}
    with patch.object(m, "_post", return_value=reply), patch.object(m, "_log_usage"):
        m.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=8)
    assert "a test reply" in open(gsl.get_logger()._path).read()
