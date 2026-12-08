"""gjuh.9: the foyer keeps snapshots of her world state over time."""
import json

from gaia_common.utils import foyer
from gaia_common.utils import palace_library as P

LINES = ["Clock: 2026-12-08 19:58:19 UTC", "Minds: Core on the GPU"]


def test_snapshot_respects_the_interval(tmp_path):
    p = tmp_path / "foyer.jsonl"
    assert foyer.snapshot(p, now=1000.0, lines=LINES)
    assert not foyer.snapshot(p, now=1000.0 + foyer.MIN_INTERVAL_S - 1, lines=LINES)
    assert foyer.snapshot(p, now=1000.0 + foyer.MIN_INTERVAL_S, lines=LINES)
    assert len(foyer.read(p, now=5000.0)) == 2


def test_keeps_only_the_changing_lines(monkeypatch):
    import gaia_common.utils.world_state as W
    monkeypatch.setattr(W, "format_world_state_snapshot", lambda *a, **k:
                        "Clock: x\nBody: easy\nSelf-knowledge: shelves\nMinds: y\nI can: tools")
    assert foyer._lines() == ["Clock: x", "Body: easy", "Minds: y"]


def test_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(foyer, "_lines", lambda: 1 / 0)
    assert foyer.snapshot(tmp_path / "f.jsonl") is False


def test_prunes_old_rows(tmp_path):
    p = tmp_path / "foyer.jsonl"
    old, now = 1_000_000.0, 1_000_000.0 + (foyer.KEEP_DAYS + 1) * 86400
    p.write_text(json.dumps({"ts": old, "lines": ["old"]}) + "\n" + json.dumps({"ts": now - 10, "lines": ["new"]}) + "\n")
    foyer._prune(p, now)
    assert [r["lines"] for r in foyer.read(p, now=now)] == [["new"]]


def test_foyer_room(tmp_path, monkeypatch):
    p = tmp_path / "foyer.jsonl"
    monkeypatch.setenv("FOYER_PATH", str(p))
    monkeypatch.setenv("GAIA_USER_TZ", "America/Los_Angeles")
    import time
    t = time.time()
    foyer.snapshot(p, now=t - 3600, lines=LINES)
    foyer.snapshot(p, now=t, lines=LINES)
    docs = P.GENERATORS["foyer"]()
    day = [k for k in docs if k != "_index.md"]
    assert day and "# How things stood on" in docs[day[-1]] and "- Minds: Core on the GPU" in docs[day[-1]]
    assert "snapshots" in docs["_index.md"]
    monkeypatch.setenv("FOYER_PATH", str(tmp_path / "none.jsonl"))
    assert P.GENERATORS["foyer"]() is None
