"""8wom: a drill's palace recall marks nothing as used.

Recall refreshes a hit's mtime so the sweep keeps it. Simon Says recalls every
30 minutes, so junk (her own wrong answers filed as knowledge) never aged out;
the drill gate sets remember=False, and recall now honours it."""
import os
import time

from gaia_common.utils.mempalace import MemPalace
from gaia_mcp.tools import _marks_use


def _palace(tmp_path):
    p = MemPalace({"root_dir": str(tmp_path / "palace"), "kg_path": str(tmp_path / "kg.sqlite3")})
    p.store("Q: who won the osmium cup\nA: the osmium team", source="test")
    files = list((tmp_path / "palace").rglob("*.aaak"))
    assert files
    old = time.time() - 86400
    for f in files:
        os.utime(f, (old, old))
    return p, files, old


def test_a_drill_recall_leaves_mtimes_alone(tmp_path):
    p, files, old = _palace(tmp_path)
    p.recall("osmium cup", include_lookups=False, touch=False)
    assert all(abs(f.stat().st_mtime - old) < 1 for f in files)


def test_a_real_recall_still_marks_use(tmp_path):
    p, files, old = _palace(tmp_path)
    out = p.recall("osmium cup", include_lookups=False)
    assert out.get("results")
    assert any(f.stat().st_mtime > old + 3600 for f in files)


def test_the_drill_gate_flag_reaches_recall():
    assert _marks_use({}) is True
    assert _marks_use({"remember": False}) is False
