"""Tests run the same in production and candidate containers: the candidate
sets GAIA_IS_CANDIDATE=1 (gx27), which makes core skip every /gpu/wake and
presence call, so tests of those paths would pass or fail by container."""
import pytest


@pytest.fixture(autouse=True)
def _not_a_candidate(monkeypatch):
    monkeypatch.delenv("GAIA_IS_CANDIDATE", raising=False)


@pytest.fixture(autouse=True)
def _cwd_is_scratch(tmp_path, monkeypatch):
    """A MagicMock config used as a path ("…/MagicMock/mock.LOGS_DIR/…") is a
    relative path: run from scratch, it lands in tmp, not in the repo (65k
    leftover files, found 2026-11-24 by om8n's tree walk)."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _shared_is_scratch(tmp_path, monkeypatch):
    """Tests never write to the live /shared. The doctor's code audit runs this
    suite inside the running gaia-core: CodeMind cycle tests without their own
    issue dir read her real ledger, aimed a stub patch at the real candidate
    second_mind.py (stopped only by the diff-safety check), noted on her real
    issue gi-2fbe7e and used one of its tries (2026-11-25); a kept fix would
    have gone to /shared/doctor/restart_requests. A test that needs one of
    these sets it again itself."""
    shared = tmp_path / "_shared"
    monkeypatch.setenv("SHARED_DIR", str(shared))
    monkeypatch.setenv("GAIA_DEPLOY_REQUESTS_DIR", str(shared / "doctor" / "restart_requests"))
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(shared / "issues"))
    monkeypatch.setenv("CODEMIND_ATTEMPTS_DIR", str(shared / "codemind" / "attempts"))
    monkeypatch.setenv("CODEMIND_CHANGELOG_PATH", str(shared / "codemind" / "changelog.jsonl"))
    # The Config singleton keeps its own "/shared" and ignores the env:
    # SessionManager wrote test sessions into her real sessions.json (tzaa).
    try:
        from gaia_core.config import get_config
        cfg = get_config()
        monkeypatch.setattr(cfg, "SHARED_DIR", str(shared), raising=False)
        monkeypatch.setattr(cfg, "SLEEP_CHECKPOINT_DIR", str(shared / "sleep_state"), raising=False)
        monkeypatch.setattr(cfg, "HISTORY_DIR", str(shared / "history"), raising=False)
    except Exception:
        pass
    # Turn timings (rdq1.7) went to the live /logs/turn_timings.jsonl: 74
    # test_ turns sat among her real ones.
    try:
        from gaia_core.cognition.agent_core import AgentCore
        monkeypatch.setattr(AgentCore, "_TURN_TIMINGS", str(shared / "turn_timings.jsonl"), raising=False)
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _live_stores_are_scratch(tmp_path, monkeypatch, _shared_is_scratch):
    """Her other stores are scratch too (8wom). Measured 2026-12-03: one doctor
    test run in the live gaia-core wrote 3 Samvega findings (684 in total came
    from test sessions), drive rows in her knowledge graph, outcome-ledger and
    second-mind lines, prompt captures, chat logs, and through the real gaia-mcp
    5 lookup records and palace entries. These paths are fixed at import, so
    SHARED_DIR alone didn't reach them."""
    root = tmp_path / "_stores"
    monkeypatch.delenv("DELIBERATION_CAPTURE_DIR", raising=False)
    monkeypatch.setenv("GAIA_CHAT_HISTORY_DIR", str(root / "chat_history"))
    patches = [
        ("gaia_common.utils.knowledge_graph", "DEFAULT_KG_PATH", root / "kg.sqlite3"),
        ("gaia_common.utils.host_facts", "GPU_SEEN_PATH", root / "gpu.json"),
        ("gaia_core.cognition.samvega", "SAMVEGA_DIR", root / "samvega"),
        ("gaia_core.cognition.drift_detector", "SAMVEGA_DIR", root / "samvega"),
        ("gaia_core.memory.journal_writer", "SAMVEGA_DIR", root / "samvega"),
        ("gaia_core.cognition.outcome_ledger", "_DEFAULT_PATH", root / "ledger.jsonl"),
        ("gaia_core.cognition.knowledge_router", "_UTILITY_SCORES_PATH", root / "utility_scores.json"),
        ("gaia_core.cognition.second_mind", "LOG_PATH", root / "second_mind.jsonl"),
    ]
    import importlib
    from pathlib import Path
    for mod, name, path in patches:
        try:
            m = importlib.import_module(mod)
        except Exception:
            continue
        old = getattr(m, name, None)
        if old is not None:
            monkeypatch.setattr(m, name, type(old)(path) if isinstance(old, Path) else str(path))
    try:
        from gaia_core.cognition import affect_runtime
        monkeypatch.setattr(affect_runtime, "_affect_kg", None)
    except Exception:
        pass
    try:
        from gaia_core.config import get_config
        monkeypatch.setattr(get_config(), "LOGS_DIR", str(root / "logs"), raising=False)
    except Exception:
        pass

    # The real gaia-mcp is out of reach: a test that needs it mocks it.
    import urllib.request

    import requests

    def _refuse(url):
        u = str(getattr(url, "full_url", url))
        if "gaia-mcp" in u or ":8765" in u:
            raise requests.exceptions.ConnectionError(f"tests don't reach the live gaia-mcp ({u})")

    _orig_request = requests.sessions.Session.request
    _orig_urlopen = urllib.request.urlopen

    def _request(self, method, url, *a, **k):
        _refuse(url)
        return _orig_request(self, method, url, *a, **k)

    def _urlopen(url, *a, **k):
        _refuse(url)
        return _orig_urlopen(url, *a, **k)
    monkeypatch.setattr(requests.sessions.Session, "request", _request)
    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)


@pytest.fixture(scope="session")
def _scratch_generation_view(tmp_path_factory):
    try:
        from gaia_core.utils import generation_stream_logger as gsl
    except Exception:
        return None
    return gsl.GenerationStreamLogger(path=str(tmp_path_factory.mktemp("generation_view") / "generation_stream.jsonl"))


@pytest.fixture(autouse=True)
def _live_generation_view_is_scratch(monkeypatch, _scratch_generation_view):
    """Mission Control's live generation view (/logs/generation_stream.jsonl):
    a test's fake reply showed there as hers ("It is Wednesday, October 28."
    from the ecnc test, each time the suite ran, 2026-12-06). One session-wide
    scratch file: a per-test one would put a directory in each test's tmp_path."""
    if _scratch_generation_view is not None:
        from gaia_core.utils import generation_stream_logger as gsl
        monkeypatch.setattr(gsl, "_instance", _scratch_generation_view)
