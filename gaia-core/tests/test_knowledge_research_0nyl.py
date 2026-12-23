"""0nyl: the sleep task knowledge_research never worked.

It posted method="tools/call" (gaia-mcp rejects it), parsed the wrong result
shapes, and wrote to /knowledge/research (read-only in gaia-core). These tests
pin the MCP call shape, the result parsing, where the note goes (a study note
under STUDY_DIR, read by knowledge_router), and when a seed is archived.
"""
import json
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gaia_core.cognition import study_syllabus as ss
from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def json(self):
        return self._p


def _mcp(search_results=None, search_error=None, page="Body of the page. " * 50,
         title="A Page", fetch_ok=True):
    """Fake requests.post for gaia-mcp; records every call."""
    calls = []

    def post(url, json=None, timeout=None):
        calls.append(json)
        if json["method"] == "web_search":
            if search_error:
                return _Resp({"jsonrpc": "2.0", "id": 1,
                              "result": {"ok": False, "error": search_error}})
            return _Resp({"jsonrpc": "2.0", "id": 1,
                          "result": {"ok": True, "results": search_results or []}})
        if json["method"] == "web_fetch":
            if not fetch_ok:
                return _Resp({"jsonrpc": "2.0", "id": 1,
                              "result": {"ok": False, "error": "blocked"}})
            return _Resp({"jsonrpc": "2.0", "id": 1,
                          "result": {"ok": True, "title": title, "content": page}})
        return _Resp({"jsonrpc": "2.0", "id": 1, "error": {"message": "unknown"}})

    return post, calls


@pytest.fixture
def sched(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDY_DIR", str(tmp_path / "studies"))
    s = SleepTaskScheduler.__new__(SleepTaskScheduler)
    s.config = MagicMock()
    s.config.constants = {"EPISTEMIC_DRIVE": {"enabled": True, "max_research_per_cycle": 3,
                                              "research_trusted_domains_only": True}}
    s.model_pool = None
    s.agent_core = None
    s._timeline = None
    s._tasks = []
    s._wake_event = threading.Event()
    s.check_interrupted = lambda: None
    s._index_study_note = MagicMock(return_value=True)
    return s


TRUSTED = {"url": "https://en.wikipedia.org/wiki/Fluid_dynamics", "trust_tier": "trusted",
           "title": "Fluid dynamics"}
RELIABLE = {"url": "https://example-reliable.org/fluids", "trust_tier": "reliable"}
UNKNOWN = {"url": "https://random-blog.test/fluids", "trust_tier": "unknown"}


class TestCallShape:
    def test_search_and_fetch_use_method_tool_params_arguments(self, sched):
        post, calls = _mcp(search_results=[UNKNOWN, TRUSTED])
        with patch.object(ss.requests, "post", side_effect=post):
            note = sched._research_topic("fluid dynamics")
        assert [c["method"] for c in calls] == ["web_search", "web_fetch"]
        assert calls[0]["params"] == {"query": "fluid dynamics"}
        assert calls[1]["params"] == {"url": TRUSTED["url"]}
        assert all(c["method"] != "tools/call" for c in calls)
        # Header the knowledge router reads
        assert note.startswith("# fluid dynamics\n")
        assert f"Source: {TRUSTED['url']}" in note
        assert "Body of the page." in note

    def test_trusted_only_skips_reliable(self, sched):
        post, calls = _mcp(search_results=[RELIABLE, UNKNOWN])
        with patch.object(ss.requests, "post", side_effect=post):
            assert sched._research_topic("fluids", trusted_only=True) == ""
        assert [c["method"] for c in calls] == ["web_search"]

    def test_not_trusted_only_accepts_reliable_never_unknown(self, sched):
        post, calls = _mcp(search_results=[UNKNOWN, RELIABLE])
        with patch.object(ss.requests, "post", side_effect=post):
            note = sched._research_topic("fluids", trusted_only=False)
        assert calls[1]["params"] == {"url": RELIABLE["url"]}
        assert "Source: https://example-reliable.org/fluids" in note

    def test_long_page_truncated(self, sched):
        post, _ = _mcp(search_results=[TRUSTED], page="x" * 20000)
        with patch.object(ss.requests, "post", side_effect=post):
            note = sched._research_topic("fluids")
        assert "[...truncated]" in note
        assert len(note) < 9000

    def test_search_failure_raises(self, sched):
        post, _ = _mcp(search_error="Rate limit exceeded for web_search. Try again later.")
        with patch.object(ss.requests, "post", side_effect=post):
            with pytest.raises(RuntimeError, match="Rate limit"):
                sched._research_topic("fluids")


class TestRun:
    def _seeds(self, *topics):
        return [(Path(f"/knowledge/seeds/s{i}.json"),
                 {"seed_type": "knowledge_gap", "seed": f"Knowledge gap — {t}."})
                for i, t in enumerate(topics)]

    def _run(self, sched, seeds, post):
        archived = []
        with patch("gaia_core.cognition.thought_seed.list_unreviewed_seeds", return_value=seeds), \
             patch("gaia_core.cognition.thought_seed.archive_seed", side_effect=archived.append), \
             patch("gaia_core.cognition.council_notes.CouncilNoteManager", MagicMock()), \
             patch.object(ss.requests, "post", side_effect=post):
            sched._run_knowledge_research()
        return archived

    def test_writes_study_note_indexes_and_archives(self, sched, tmp_path):
        post, _ = _mcp(search_results=[TRUSTED])
        archived = self._run(sched, self._seeds("Fluid dynamics"), post)
        note = tmp_path / "studies" / "sleep_research" / "notes" / "fluid_dynamics.md"
        assert note.is_file()
        assert note.read_text().startswith("# Fluid dynamics\n")
        sched._index_study_note.assert_called_once_with(str(note))
        assert archived == ["s0.json"]

    def test_note_is_found_by_the_study_glob(self, sched, tmp_path):
        """The studies knowledge base indexes */notes/*.md under STUDY_DIR."""
        post, _ = _mcp(search_results=[TRUSTED])
        self._run(sched, self._seeds("Fluid dynamics"), post)
        found = list((tmp_path / "studies").glob("*/notes/*.md"))
        assert [p.name for p in found] == ["fluid_dynamics.md"]
        from gaia_core.cognition.knowledge_router import _study_header
        topic, url = _study_header(str(found[0]))
        assert (topic, url) == ("Fluid dynamics", TRUSTED["url"])

    def test_no_acceptable_page_archives_without_note(self, sched, tmp_path):
        post, _ = _mcp(search_results=[UNKNOWN])
        archived = self._run(sched, self._seeds("Obscure thing"), post)
        assert archived == ["s0.json"]
        assert not list((tmp_path / "studies").glob("*/notes/*.md"))
        sched._index_study_note.assert_not_called()

    def test_lookup_failure_keeps_seed(self, sched):
        post, _ = _mcp(search_results=[TRUSTED], fetch_ok=False)
        archived = self._run(sched, self._seeds("Fluids"), post)
        assert archived == []
        sched._index_study_note.assert_not_called()

    def test_rate_limit_stops_the_cycle(self, sched):
        post, calls = _mcp(search_error="Rate limit exceeded for web_search.")
        archived = self._run(sched, self._seeds("A topic", "B topic"), post)
        assert archived == []
        assert len(calls) == 1

    def test_already_researched_topic_not_refetched(self, sched, tmp_path):
        notes = tmp_path / "studies" / "sleep_research" / "notes"
        notes.mkdir(parents=True)
        (notes / "fluid_dynamics.md").write_text("# Fluid dynamics\n\nSource: x\n")
        post, calls = _mcp(search_results=[TRUSTED])
        archived = self._run(sched, self._seeds("Fluid dynamics"), post)
        assert calls == []
        assert archived == ["s0.json"]

    def test_disabled_does_nothing(self, sched):
        sched.config.constants = {"EPISTEMIC_DRIVE": {"enabled": False}}
        post, calls = _mcp(search_results=[TRUSTED])
        archived = self._run(sched, self._seeds("Fluids"), post)
        assert calls == [] and archived == []


class TestIndexRequest:
    def test_index_add_payload(self, monkeypatch):
        s = SleepTaskScheduler.__new__(SleepTaskScheduler)
        monkeypatch.setenv("STUDY_ENDPOINT", "http://study.test:1")
        seen = {}

        class _R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data.decode())
            return _R()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            assert s._index_study_note("/knowledge/studies/sleep_research/notes/x.md")
        assert seen["url"] == "http://study.test:1/index/add"
        assert seen["body"] == {"knowledge_base_name": "studies",
                                "file_path": "/knowledge/studies/sleep_research/notes/x.md"}
