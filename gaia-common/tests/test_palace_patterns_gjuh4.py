"""gjuh.4: the patterns wing, shelves mirrored from the sleep miner's patterns.json."""

import json
from pathlib import Path

from gaia_common.utils.mempalace import MemPalace
from gaia_common.utils.palace_library import _gen_outcome_patterns


def _pattern(room, kind, key, who="person", shape="fails", statement="s", n=10):
    return {"id": f"pt-{kind}{key[0]}{who}", "room": room, "kind": kind, "who": who, "key": key,
            "statement": statement, "n": n, "weight": 4.2, "confidence": 0.6, "shape": shape,
            "last_seen": "2026-12-06"}


PATTERNS = {
    "generated_at": 1796600000, "half_life_days": 14, "lived": 5538,
    "patterns": [
        _pattern("tools", "execution", ["file", "read", "routing"], who="self",
                 statement="file(read) via routing: 0 of 71 succeeded [in my own processes]."),
        _pattern("tools", "choice", ["read_file", "file"], statement="When I chose file on 'read_file' turns, it worked 40 of 51."),
        _pattern("tools", "selection", ["chat", "decide"], shape="works", statement="Tool choice on 'chat' turns."),
        _pattern("memory", "lookup", ["ground"], shape="mixed", statement="'ground' memory lookups found something 216 of 234."),
        _pattern("conversation", "disputed", ["recall lookup"], statement="A turn that used recall lookup was disputed."),
    ],
}


def _write(tmp_path, monkeypatch, data=PATTERNS) -> Path:
    p = tmp_path / "patterns.json"
    p.write_text(json.dumps(data))
    monkeypatch.setenv("OUTCOME_PATTERNS_PATH", str(p))
    return p


def test_tools_room_one_doc_per_tool(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    docs = _gen_outcome_patterns("tools")
    assert set(docs) == {"file.md", "_choosing_tools.md", "_index.md"}
    file_doc = docs["file.md"]
    assert "## Asked by people" in file_doc and "## In my own processes" in file_doc
    assert "0 of 71 succeeded" in file_doc and "evidence: 10 turns" in file_doc
    assert "file.md: 2 patterns, 2 where things went wrong" in docs["_index.md"]
    assert "5538 turns" in docs["_index.md"]


def test_memory_and_conversation_rooms(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    assert "216 of 234" in _gen_outcome_patterns("memory")["lookups.md"]
    assert "disputed" in _gen_outcome_patterns("conversation")["disputed_turns.md"]


def test_unseen_source_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTCOME_PATTERNS_PATH", str(tmp_path / "nope.json"))
    assert _gen_outcome_patterns("tools") is None


def _palace(tmp_path):
    return MemPalace({
        "root_dir": str(tmp_path / "palace"), "kg_path": str(tmp_path / "kg.sqlite3"),
        "wings": {"patterns": {"description": "Patterns", "rooms": {"tools": "Tools", "memory": "Memory"}}},
        "sync_sources": {
            "patterns/tools": [{"generator": "outcome_patterns", "args": {"room": "tools"}}],
            "patterns/memory": [{"generator": "outcome_patterns", "args": {"room": "memory"}}],
        },
        "sync_interval_seconds": 0,
    })


def test_palace_syncs_reads_and_keeps_shelf_when_source_unseen(tmp_path, monkeypatch):
    src = _write(tmp_path, monkeypatch)
    palace = _palace(tmp_path)
    palace.library.sync()
    got = palace.read(doc="file.md", wing="patterns", room="tools")
    assert "0 of 71 succeeded" in json.dumps(got)
    # a container that can't see /shared must not empty the shelf
    src.unlink()
    palace.library.sync()
    assert "0 of 71 succeeded" in json.dumps(palace.read(doc="file.md", wing="patterns", room="tools"))


def test_fixed_pattern_leaves_the_shelf(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    palace = _palace(tmp_path)
    palace.library.sync()
    _write(tmp_path, monkeypatch, {**PATTERNS, "patterns": [p for p in PATTERNS["patterns"]
                                                          if p["key"][0] != "file" and p["key"][-1] != "file"]})
    palace.library.sync()
    names = {d["doc"] for d in palace.library.list_docs("patterns", "tools")}
    assert "file.md" not in names and "_choosing_tools.md" in names
