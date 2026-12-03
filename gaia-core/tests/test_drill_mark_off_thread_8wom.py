"""8wom: a drill's calls carry the drill mark even off the turn's thread.

The 2026-12-03 Simon gate refreshed lookup memory: the semantic probe called
gaia-mcp directly (no mcp_client), so its recalls and web searches carried no
drill mark and wrote as if a person had asked."""
import json

from gaia_core.utils import mcp_client
from gaia_core.utils.generation_stream_logger import _request_session


def test_an_explicit_drill_session_is_marked():
    p = mcp_client.turn_params({"query": "x"}, "simon-20261203-1")
    assert p["_drill"] == "simon-20261203-1"
    assert p["_speaker"]["operator"] is False


def test_off_the_turn_thread_the_request_session_is_used():
    tok = _request_session.set("probe-past-1")
    try:
        assert mcp_client.turn_params({})["_drill"] == "probe-past-1"
    finally:
        _request_session.reset(tok)


def test_a_person_is_not_marked_as_a_drill():
    assert "_drill" not in mcp_client.turn_params({}, "discord_dm_42")


def test_the_probes_direct_calls_carry_the_drill_mark(monkeypatch):
    from gaia_core.cognition import semantic_probe as sp
    sent = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"result": {"results": []}}).encode()

    def fake_urlopen(req, timeout=0):
        sent.append(json.loads(req.data))
        return _Resp()
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    sp._web_search_fallback(["Mount Rainier"], "simon-20261203-2")
    assert {m["method"] for m in sent} >= {"palace_recall_lookup", "web_search"}
    assert all(m["params"].get("_drill") == "simon-20261203-2" for m in sent)
