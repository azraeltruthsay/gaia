"""nr5h.1.1: CodeMind's fix prompts carry the sections of her library about the file."""
from gaia_common.utils.codemind_engine import CodeMindEngine
from gaia_core.cognition.sleep_task_scheduler import SleepTaskScheduler

FILE = "/gaia/GAIA_Project/candidates/gaia-core/gaia_core/cognition/widget_loop.py"
ORIGINAL = "def turn():\n    return 1\n"


def _library(tmp_path, monkeypatch):
    (tmp_path / "blueprints").mkdir()
    (tmp_path / "blueprints" / "WIDGETS.md").write_text("# Widgets\nwidget_loop.py turns once a minute.\n")
    monkeypatch.setenv("CODEMIND_KNOWLEDGE_DIR", str(tmp_path))


def test_documents_by_budget(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch)
    assert "widget_loop.py turns once a minute" in SleepTaskScheduler._codemind_documents({}, FILE, "it fails")
    assert SleepTaskScheduler._codemind_documents({"documents_budget": 0}, FILE, "it fails") == ""
    monkeypatch.setenv("CODEMIND_KNOWLEDGE_DIR", str(tmp_path / "none"))
    assert SleepTaskScheduler._codemind_documents({}, FILE, "it fails") == ""


def test_a_broken_library_never_fails_the_fix(monkeypatch):
    def boom(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr("gaia_common.utils.codemind_docs.fetch", boom)
    assert SleepTaskScheduler._codemind_documents({}, FILE, "it fails") == ""


def test_the_rounds_prompt_has_them(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch)
    rounds = SleepTaskScheduler._codemind_rounds(CodeMindEngine, {"rounds": {"max": 1}, "patch_mode": True},
                                                 {}, FILE, "it fails", ORIGINAL, ORIGINAL)
    prompt = rounds.make_prompt("it fails", ORIGINAL)
    assert prompt.index("GAIA DOCUMENTS ABOUT THIS CODE") < prompt.index("CURRENT CODE")


def test_the_plain_path_has_them(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch)
    s = object.__new__(SleepTaskScheduler)
    asked = []
    s._codemind_propose = lambda prompt: asked.append(prompt) or "CANNOT_FIX: no"
    assert s._codemind_propose_fix(CodeMindEngine, FILE, "it fails", ORIGINAL, {"patch_mode": True}) is None
    assert "widget_loop.py turns once a minute" in asked[0]
