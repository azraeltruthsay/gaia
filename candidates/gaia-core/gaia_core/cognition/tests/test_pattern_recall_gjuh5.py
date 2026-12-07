"""gjuh.5: what happened before, in front of the tool selector."""

import json
import uuid

import pytest

from gaia_common.protocols.cognition_packet import CognitionPacket, Content, Context, Header, Intent
from gaia_core.cognition import outcome_ledger, pattern_recall
from gaia_core.cognition.tool_selector import select_tool


def _choice(who, intent, tool, ok, n, shape, conf, bad_rate, weight=10.0):
    return {"id": f"pt-{who}{intent}{tool}", "room": "tools", "kind": "choice", "who": who,
            "key": [intent, tool], "n": n, "weight": weight, "outcomes": {"ok": ok},
            "shape": shape, "confidence": conf, "bad_rate": bad_rate, "last_seen": "2026-12-06"}


PATTERNS = [
    _choice("self", "read_file", "worldbuild", 1, 59, "fails", 0.70, 0.98),
    _choice("self", "read_file", "file", 116, 233, "fails", 0.35, 0.50),
    _choice("self", "read_file", "knowledge", 30, 31, "works", 0.0, 0.03),
    _choice("person", "chat", "web", 38, 40, "mixed", 0.03, 0.05),
    _choice("person", "chat", "worldbuild", 1, 3, "fails", 0.5, 0.66, weight=1.0),   # too thin
]


@pytest.fixture
def patterns(tmp_path, monkeypatch):
    p = tmp_path / "patterns.json"
    p.write_text(json.dumps({"patterns": PATTERNS}))
    monkeypatch.setenv("OUTCOME_PATTERNS_PATH", str(p))
    monkeypatch.setenv("OUTCOME_LEDGER_PATH", str(tmp_path / "ledger.jsonl"))
    pattern_recall._cache.update(path=None, mtime=None, by_key={})
    return p


def _packet(session="gaia_heartbeat_session", intent="read_file", text="read the campaign notes"):
    return CognitionPacket(header=Header(session_id=session, packet_id=str(uuid.uuid4())),
                           content=Content(original_prompt=text), intent=Intent(user_intent=intent),
                           context=Context())


class _Model:
    def __init__(self):
        self.prompt = ""

    def create_chat_completion(self, messages, **kwargs):
        self.prompt = messages[-1]["content"]
        body = {"selected_tool": "file", "params": json.dumps({"action": "read", "path": "/knowledge/x.md"}),
                "reasoning": "t", "confidence": 0.8}
        return {"choices": [{"message": {"content": json.dumps(body)}}]}


def test_worst_and_best_for_this_kind_of_request(patterns):
    got = pattern_recall.relevant("self", "read_file")
    assert [p["key"][1] for p in got] == ["worldbuild", "knowledge"]


def test_nothing_thin_unknown_or_for_drills(patterns):
    # worldbuild's 1 of 3 is too thin to show; web's 38 of 40 is shown
    assert [p["key"][1] for p in pattern_recall.relevant("person", "chat")] == ["web"]
    assert pattern_recall.relevant("self", "") == []
    assert pattern_recall.relevant("drill", "read_file") == []
    assert pattern_recall.relevant("person", "nothing_like_it") == []


def test_off_by_default_and_ledger_untouched(patterns, monkeypatch):
    monkeypatch.delenv("PATTERN_RECALL", raising=False)
    model = _Model()
    select_tool(_packet(), "read the campaign notes", model)
    assert "OWN RECORD" not in model.prompt
    rec = list(outcome_ledger.read())[-1]
    assert "recall_arm" not in rec and "patterns" not in rec


def test_on_shows_counts_as_facts_and_records_them(patterns, monkeypatch):
    monkeypatch.setenv("PATTERN_RECALL", "1")
    model = _Model()
    select_tool(_packet(), "read the campaign notes", model)
    assert "worldbuild, chosen on 'read_file' requests: worked 1 of 59 times" in model.prompt
    assert "knowledge, chosen on 'read_file' requests: worked 30 of 31 times" in model.prompt
    block = model.prompt.split("OWN RECORD", 1)[1].split("USER REQUEST", 1)[0].lower()
    assert not any(w in block for w in ("should", "avoid", "prefer", "don't", "never"))
    rec = list(outcome_ledger.read())[-1]
    assert rec["recall_arm"] == "on" and rec["patterns"] == ["pt-selfread_fileworldbuild", "pt-selfread_fileknowledge"]


def test_ab_splits_by_packet_and_records_the_arm(patterns, monkeypatch):
    monkeypatch.setenv("PATTERN_RECALL", "ab")
    arms = {pattern_recall.arm(str(uuid.uuid4())) for _ in range(40)}
    assert arms == {"on", "off"}
    pid = "00000000-0000-0000-0000-000000000000"
    assert pattern_recall.arm(pid) == pattern_recall.arm(pid)


def test_missing_patterns_file_costs_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTCOME_PATTERNS_PATH", str(tmp_path / "none.json"))
    monkeypatch.setenv("PATTERN_RECALL", "1")
    pattern_recall._cache.update(path=None, mtime=None, by_key={})
    assert pattern_recall.block_for(_packet()) == ("", [], "on")
