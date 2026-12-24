"""Level 4: tasks carry read-only GAIA files (=== context <path>) that her
file connects to; they are written beside it and shown to her."""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = next((p / "scripts" / "build_practice.py" for p in Path(__file__).resolve().parents
               if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(SCRIPT is None, reason="scripts/ isn't mounted")

TASK = """=== title
Greeting
=== file
gaia/hello/greet.py
=== spec
Write greet() -> the configured greeting.
=== visible
from gaia.hello.greet import greet
def test_greet():
    assert greet() == "hi"
=== hidden
from gaia.hello.greet import greet
def test_env_SECRET(monkeypatch):
    monkeypatch.setenv("GREETING", "yo")
    assert greet() == "yo"
=== solution
from gaia.settings import value
def greet():
    return value("GREETING")
=== context gaia/settings.py
import os
DEFAULTS = {"GREETING": "hi"}
def value(name):
    return os.environ.get(name, DEFAULTS[name])
"""


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_TOOLS", "1")
    spec = importlib.util.spec_from_file_location("build_practice", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_context_files_are_parsed_written_and_shown(bp):
    t = bp.parse_task(TASK, "g", 4)
    assert list(t["context"]) == ["gaia/settings.py"] and "DEFAULTS" in t["context"]["gaia/settings.py"]
    assert bp.judge(t, t["solution"]) == ("built", "")
    assert bp.judge(t, "def greet():\n    return 'hi'\n")[0] == "hidden tests fail"     # hardcoded
    p = bp.build_prompt(t)
    assert "gaia/settings.py:\n```python\nimport os" in p and "standard library and the GAIA files shown" in p
    assert "SECRET" not in p


def test_a_context_section_must_name_its_file(bp):
    with pytest.raises(ValueError, match="names its file"):
        bp.parse_task(TASK.replace("=== context gaia/settings.py", "=== context"), "g", 4)


def test_tasks_without_context_read_as_before(bp):
    t = bp.parse_task(TASK.split("=== context")[0].replace("from gaia.settings import value\n", "")
                      .replace('value("GREETING")', '"hi"'), "g", 1)
    assert "context" not in t and "standard library only" in bp.build_prompt(t)
