"""Her library (nr5h.1): level 4 lists the documents instead of pasting them
(PRACTICE_LOOKUP=1), and she reads them with her CFR tools, cfr_status and
cfr_focus. Reading doesn't use up a try."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "scripts" / "build_practice.py").is_file()), None)
pytestmark = pytest.mark.skipif(ROOT is None, reason="scripts/ isn't mounted")

TASK = '''=== title
Double.
=== file
gaia/twice.py
=== spec
Write twice(n): n times the config value FACTOR.
=== visible
from gaia.twice import twice
def test_twice():
    assert twice(3) == 6
=== hidden
from gaia.twice import twice
def test_zero_SECRET():
    assert twice(0) == 0
=== solution
from gaia.settings import FACTOR


def twice(n):
    return n * FACTOR
=== context gaia/settings.py
"""Settings every GAIA module reads."""
FACTOR = 2
=== library docs/CONVENTIONS.md
# How GAIA code is written
Settings come from gaia.settings.
'''
GOOD = "```python\nfrom gaia.settings import FACTOR\n\n\ndef twice(n):\n    return n * FACTOR\n```"


@pytest.fixture
def bp(monkeypatch):
    monkeypatch.setenv("PRACTICE_LOOKUP", "1")
    monkeypatch.setenv("PRACTICE_NOTES", "0")
    spec = importlib.util.spec_from_file_location("build_practice", ROOT / "scripts" / "build_practice.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_practice"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def lib():
    sys.path.insert(0, str(ROOT / "candidates" / "gaia-common"))
    from gaia_common.utils import codemind_library
    return codemind_library


def test_the_prompt_lists_and_does_not_paste(bp):
    task = bp.parse_task(TASK, "t", 4)
    prompt = bp.build_prompt(task)
    assert "- gaia/settings.py (1 section): Settings every GAIA module reads." in prompt
    assert "- docs/CONVENTIONS.md (1 section): How GAIA code is written" in prompt
    assert "FACTOR = 2" not in prompt and "cfr_focus <document> <section>" in prompt
    assert "GAIA code files listed" in prompt and "SECRET" not in prompt


def test_the_answer_format_allows_reading(bp):
    # 2026-12-20: with only code allowed on the last line she skipped reading
    task = bp.parse_task(TASK, "t", 4)
    assert bp.build_prompt(task).endswith("No explanation. Or, to read first: only CFR lines.")
    retry = bp.retry_prompt("P", task, [("x = 1", "visible tests fail", "FAILED t")])
    assert retry.endswith("in one ```python code block. Or, to read first: only CFR lines.")


def test_reading_first_does_not_use_a_try(bp):
    task = bp.parse_task(TASK, "t", 4)
    asked = []
    answers = iter(["cfr_focus gaia/settings.py 0\ncfr_status docs/CONVENTIONS.md", GOOD])

    def ask(prompt, t):
        asked.append(prompt)
        return next(answers)
    row = bp.run_task(task, ask, rounds=1, temps=[0.3])
    assert row["outcome"] == "built" and len(row["tries"]) == 1
    assert "FACTOR = 2" in asked[1] and "cfr_status docs/CONVENTIONS.md: 1 section" in asked[1]
    assert row["tries"][0]["lookups"][0]["asked"] == [["cfr_focus", "gaia/settings.py", 0],
                                                       ["cfr_status", "docs/CONVENTIONS.md", None]]


def test_what_she_read_stays_on_her_retry(bp):
    task = bp.parse_task(TASK, "t", 4)
    asked = []
    answers = iter(['cfr_focus(doc_id="gaia/settings.py", section_index=0)',
                    "```python\ndef twice(n):\n    return n * 3\n```", GOOD])

    def ask(prompt, t):
        asked.append(prompt)
        return next(answers)
    row = bp.run_task(task, ask, rounds=2, temps=[0.3])
    assert row["outcome"] == "built" and len(row["tries"]) == 2
    assert "--- What you read ---" in asked[2] and "FACTOR = 2" in asked[2]


def test_reading_is_bounded(bp):
    task = bp.parse_task(TASK, "t", 4)
    row = bp.run_task(task, lambda p, t: "cfr_status gaia/settings.py", rounds=1, temps=[0.3])
    assert row["outcome"] == "no usable code" and len(row["tries"][0]["lookups"]) == bp.LOOKUP_CALLS


def test_docs_mode_pastes_the_code_and_lists_the_documents(bp, monkeypatch):
    monkeypatch.setenv("PRACTICE_LOOKUP", "docs")
    task = bp.parse_task(TASK, "t", 4)
    prompt = bp.build_prompt(task)
    assert "FACTOR = 2" in prompt and "GAIA files shown" in prompt
    assert "- docs/CONVENTIONS.md (1 section): How GAIA code is written" in prompt
    assert "- gaia/settings.py (1 section)" not in prompt and prompt.endswith("Or, to read first: only CFR lines.")
    answers = iter(["cfr_focus docs/CONVENTIONS.md 0", GOOD])
    row = bp.run_task(task, lambda p, t: next(answers), rounds=1, temps=[0.3])
    assert row["outcome"] == "built"
    assert row["tries"][0]["lookups"][0]["asked"] == [["cfr_focus", "docs/CONVENTIONS.md", 0]]


def test_off_by_default_pastes_as_before(bp, monkeypatch):
    monkeypatch.delenv("PRACTICE_LOOKUP")
    prompt = bp.build_prompt(bp.parse_task(TASK, "t", 4))
    assert "FACTOR = 2" in prompt and "cfr_focus" not in prompt and "CONVENTIONS" not in prompt
    assert "CFR lines" not in prompt


def test_sections_rejoin_exactly(lib):
    code = '"""Mod."""\nimport os\n\n\n# helper\n@dec\ndef a():\n    return 1\n\n\nclass B:\n    x = 1\n' * 1
    code = code + "".join(f"\n\ndef f{i}():\n    return '{'x' * 400}'\n" for i in range(20))
    parts = lib.sections("m.py", code)
    assert "".join(t for _, t in parts) == code
    assert [p[0] for p in parts][:3] == ["module head: imports and constants", "def a", "class B"]
    assert parts[1][1].startswith("# helper\n@dec\n")
    page = "# Title\nintro\n" + "".join(f"## Part {i}\n{'w ' * 600}\n" for i in range(6))
    md = lib.sections("p.md", page)
    assert "".join(t for _, t in md) == page and md[1][0] == "Part 0" and len(md) == 7


def test_a_page_is_cut_where_sections_fit(lib):
    page = "# Title\n" + "".join(f"## Part {i}\n" + "".join(f"### Sub {i}.{k}\n{'w ' * 1200}\n" for k in range(3))
                                 for i in range(2))
    cut = lib.sections("p.md", page)
    assert "".join(t for _, t in cut) == page
    assert [x[0] for x in cut][:3] == ["the start", "Sub 0.0", "Sub 0.1"] and len(cut) == 7
    assert lib.describe("m.py", '"""First line\nof the first paragraph.\n\nMore."""\n') == \
        "First line of the first paragraph."


def test_requests_as_she_writes_them(lib):
    library = lib.Library({"gaia/settings.py": '"""Settings."""\nFACTOR = 2\n'})
    copied = ("cfr_status gaia/settings.py - its sections, one line each\n"
              "cfr_focus gaia/settings.py 0  - that section in full, with the other sections' topics\n")
    assert library.requests(copied) == [("cfr_status", "gaia/settings.py", None), ("cfr_focus", "gaia/settings.py", 0)]
    then_code = "cfr_focus gaia/settings.py 0\n\nSCOPE: change f\nTOOL: functions\n```python\nx = 1\n```\n"
    assert library.requests(then_code) == [("cfr_focus", "gaia/settings.py", 0)]
    assert library.requests("```python\nx = 1  # see cfr_focus gaia/settings.py 0\n```\ncfr_focus gaia/settings.py 0\n") is None


def test_requests_and_reads(lib):
    library = lib.Library({"a.md": "# A\nshort\n", "b.py": '"""B."""\nX = 1\n'})
    assert library.requests("```python\ncfr_focus a.md 0\n```") is None
    assert library.requests("I think I'll just write it.") is None
    assert library.requests("cfr_focus: a.md 0\ncfr_focus a.md 0\ncfr_status b.py") == \
        [("cfr_focus", "a.md", 0), ("cfr_status", "b.py", None)]
    assert "there is no such document" in library.read("cfr_focus", "z.md", 0)
    assert library.read("cfr_focus", "b.py", None).startswith("cfr_focus b.py 0 (the whole document):\n```python\n")
    assert "give a section from 0 to 0" in library.read("cfr_focus", "a.md", 5)


NAMED = TASK.replace("FACTOR.\n", "FACTOR, as docs/CONVENTIONS.md says.\n") + '''=== library docs/OTHER.md
# Something else
Not named.
'''


def test_named_mode_pastes_the_documents_the_spec_names(bp, monkeypatch):
    # 2026-12-21: listed only, she read none in 30 tries; CodeMind fetches them
    monkeypatch.setenv("PRACTICE_LOOKUP", "named")
    task = bp.parse_task(NAMED, "t", 4)
    assert bp.named_docs(task) == ["docs/CONVENTIONS.md"]
    prompt = bp.build_prompt(task)
    assert "FACTOR = 2" in prompt and "GAIA documents the spec names:" in prompt
    assert "Settings come from gaia.settings." in prompt and "Not named." not in prompt
    assert "- docs/OTHER.md (1 section)" in prompt and "- docs/CONVENTIONS.md (" not in prompt
    assert prompt.endswith("Or, to read first: only CFR lines.")


def test_named_mode_with_nothing_else_to_read(bp, monkeypatch):
    monkeypatch.setenv("PRACTICE_LOOKUP", "named")
    prompt = bp.build_prompt(bp.parse_task(NAMED.split("=== library docs/OTHER.md")[0], "t", 4))
    assert "Settings come from gaia.settings." in prompt and "cfr_focus" not in prompt
    assert "CFR lines" not in prompt


def test_names_match_by_file_name_too(bp):
    task = bp.parse_task(NAMED.replace("docs/CONVENTIONS.md says", "CONVENTIONS.md says"), "t", 4)
    assert bp.named_docs(task) == ["docs/CONVENTIONS.md"]
    assert bp.named_docs(bp.parse_task(TASK, "t", 4)) == []


def test_unread_facts_in_the_list_and_on_a_retry(bp, monkeypatch):
    monkeypatch.setenv("PRACTICE_LOOKUP", "docs")
    monkeypatch.setenv("PRACTICE_UNREAD", "1")
    task = bp.parse_task(NAMED, "t", 4)
    prompt = bp.build_prompt(task)
    assert "- docs/CONVENTIONS.md (the spec names it; its text isn't in this prompt; 1 section)" in prompt
    assert "- docs/OTHER.md (1 section)" in prompt
    fail = [("x = 1", "visible tests fail", "FAILED t")]
    assert "The spec names docs/CONVENTIONS.md; you haven't read it on this task." in bp.retry_prompt("P", task, fail)
    read = [("cfr_focus", "docs/CONVENTIONS.md", 0)]
    assert "haven't read" not in bp.retry_prompt("P", task, fail, read=read)
    monkeypatch.delenv("PRACTICE_UNREAD")
    assert "haven't read" not in bp.retry_prompt("P", task, fail)
    assert "the spec names it" not in bp.build_prompt(task)
