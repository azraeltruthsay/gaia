"""The references report: what counts as a reference that leads nowhere (o8py, yvvq)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("generate_inventory", Path(__file__).parents[1] / "generate_inventory.py")
gi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gi)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(gi, "ROOT", tmp_path)
    monkeypatch.setattr(gi, "rel", lambda p: str(Path(p).relative_to(tmp_path)))

    def make(docs, files=("gaia-core/gaia_core/real.py", "gaia-core/tests/test_real.py")):
        for f in files:
            (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / f).write_text("")
        for name, text in docs.items():
            p = tmp_path / "knowledge" / "blueprints" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return tmp_path
    return make


def test_missing_files_are_found_and_tests_count_as_files(root):
    root({"A.md": "See `gaia_core/real.py`, `gaia-core/tests/test_real.py` and `gaia_core/gone.py`."})
    assert gi.references() == {"knowledge/blueprints/A.md": ["gaia_core/gone.py"]}


def test_a_reference_the_text_says_is_gone_or_planned(root):
    root({"A.md": "`old.py` (removed) and `next.py` *(planned)* and `idea.py` (proposed, not built); `gone.py` here."})
    assert gi.references() == {"knowledge/blueprints/A.md": ["gone.py"]}


def test_historical_and_concept_documents_are_listed_apart(root):
    root({"OLD.md": "<!-- historical: pre-SOA -->\n# Old\n`app/x.py`\n",
          "IDEA.md": "# Idea\n\n**Status:** Concept / Not Scheduled\n\n`render.sh`\n",
          "LIVE.md": "# Live\n\n**Status:** Implemented\n\n`missing.py`\n"})
    assert gi.references() == {"knowledge/blueprints/LIVE.md": ["missing.py"]}
    page = gi.render_references(gi.references())
    assert "## Concepts and proposals" in page and "- knowledge/blueprints/IDEA.md" in page
    assert "## Marked historical" in page and "- knowledge/blueprints/OLD.md" in page
