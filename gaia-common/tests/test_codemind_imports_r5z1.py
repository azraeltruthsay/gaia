"""r5z1: when she writes a regression test she sees what the module imports
from the rest of the code, as defined there."""
from pathlib import Path

from gaia_common.utils.codemind_engine import CodeMindEngine
from gaia_common.utils.codemind_regression import imported_definitions

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "candidates" / "gaia-common").is_dir()) \
    if any((p / "candidates" / "gaia-common").is_dir() for p in Path(__file__).resolve().parents) else None


def _tree(tmp_path):
    mod = tmp_path / "candidates" / "gaia-common" / "gaia_common" / "utils"
    mod.mkdir(parents=True)
    (mod / "kinds.py").write_text(
        'import os\n\nUNKNOWN = "unknown"\nNEWS = "news"\nOTHER = 5\n\n'
        'TABLE = {NEWS: 7, UNKNOWN: 30}\n\n\n'
        'def life(kind):\n    """Days."""\n    return TABLE.get(kind, TABLE[UNKNOWN])\n\n\n'
        'def unrelated():\n    return OTHER\n')
    return tmp_path


def test_the_imported_names_and_what_they_use(tmp_path):
    root = _tree(tmp_path)
    out = imported_definitions("from gaia_common.utils.kinds import life\nimport json\n", root)
    assert out.startswith("# gaia_common.utils.kinds")
    for shown in ("def life(kind):", "TABLE = {NEWS: 7, UNKNOWN: 30}", 'UNKNOWN = "unknown"', 'NEWS = "news"'):
        assert shown in out
    assert "unrelated" not in out and "OTHER" not in out


def test_nothing_imported_from_the_code_base(tmp_path):
    root = _tree(tmp_path)
    assert imported_definitions("import json\nfrom os import path\n", root) == ""
    assert imported_definitions("from gaia_common.utils.missing import x\n", root) == ""
    assert imported_definitions("def broken(:\n", root) == ""


def test_it_has_a_limit(tmp_path):
    root = _tree(tmp_path)
    assert len(imported_definitions("from gaia_common.utils.kinds import life\n", root, limit=40)) <= 45


def test_both_prompts_show_it():
    uses = "# gaia_common.utils.kinds\ndef life(kind): ..."
    assert uses in CodeMindEngine.build_regression_test_prompt("f.py", "m", "bug", "code", uses=uses)
    assert uses in CodeMindEngine.build_test_recheck_prompt("m", "bug", "code", "fix", "test", "report", uses=uses)
    assert "WHAT IT IMPORTS" not in CodeMindEngine.build_regression_test_prompt("f.py", "m", "bug", "code")


def test_the_planted_bug_shows_the_half_lives():
    if ROOT is None:
        return
    src = (ROOT / "candidates/gaia-common/gaia_common/utils/recency.py").read_text()
    out = imported_definitions(src, ROOT)
    assert "def halflife_seconds" in out and "HALFLIFE" in out and "UNKNOWN:" in out
