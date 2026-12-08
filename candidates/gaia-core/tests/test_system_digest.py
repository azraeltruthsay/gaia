"""gjuh.9: the system digest groups log lines by signature, counts them, says
whether each is still happening, and tells her which open issues' errors
have stopped (the 2026-12-08 triage, by code)."""
import json
from datetime import datetime, timedelta, timezone

from gaia_core.cognition import system_digest as S

NOW = datetime(2026, 12, 8, 19, 0, tzinfo=timezone.utc)


def _line(when, level, logger, msg, svc="gaia-core"):
    return f"{when.isoformat()} [{svc}] {level}:{logger}:{msg}\n"


def _logs(tmp_path):
    rows = []
    for d in range(1, 5):  # an error that stopped three days ago
        rows.append(_line(NOW - timedelta(days=d + 2), "ERROR", "GAIA.MCPClient",
                          f"[2026-12-0{d}T01:02:03+00:00] call_jsonrpc failed: 500 Server Error for url: http://gaia-mcp:8765/jsonrpc"))
    for h in range(0, 48, 2):  # steady
        rows.append(_line(NOW - timedelta(hours=h + 1), "WARNING", "GAIA.TopicManager",
                          "No existing topic cache found at /knowledge/system_reference/topic_cache.json."))
    rows.append(_line(NOW - timedelta(hours=2), "ERROR", "GAIA.Tools",
                      "write_file failed for /knowledge/a/b_1.md: 'x' requires human approval (action_id=0e1f2a3b-1c2d-4e5f-8a9b-0c1d2e3f4a5b)"))
    rows.append(_line(NOW - timedelta(hours=3), "ERROR", "GAIA.Tools",
                      "write_file failed for /knowledge/c/d_2.md: 'y' requires human approval (action_id=9e8f7a6b-1c2d-4e5f-8a9b-0c1d2e3f4a5b)"))
    rows.append(_line(NOW - timedelta(hours=1), "INFO", "GAIA.X", "fine"))
    rows.sort()
    (tmp_path / "gaia-core.log").write_text("".join(rows))
    return tmp_path


def test_signature_drops_what_changes():
    a = S.signature("write_file failed for /knowledge/a/b_1.md: 'x' (action_id=0e1f2a3b-1c2d-4e5f-8a9b-0c1d2e3f4a5b)")
    b = S.signature("write_file failed for /knowledge/c/d.md: 'yy' (action_id=9e8f7a6b-1c2d-4e5f-8a9b-0c1d2e3f4a5b)")
    assert a == b
    assert S.signature("POST http://gaia-prime:7777/v1 took 12.5s") == S.signature("POST http://x:1/y took 3s")


def test_scan_counts_and_trends(tmp_path):
    sigs = S.scan_logs(("gaia-core",), _logs(tmp_path), now=NOW)
    by = {g["logger"]: g for g in sigs}
    assert by["GAIA.MCPClient"]["trend"] == "stopped" and by["GAIA.MCPClient"]["total"] == 4
    assert by["GAIA.TopicManager"]["trend"] == "steady" and by["GAIA.TopicManager"]["last24"] == 12
    assert by["GAIA.Tools"]["total"] == 2 and by["GAIA.Tools"]["trend"] == "new"
    assert "GAIA.X" not in by
    assert sigs[0]["level"] == "ERROR"


def test_issue_recurrence_reads_log_evidence_only(tmp_path, monkeypatch):
    sigs = S.scan_logs(("gaia-core",), _logs(tmp_path), now=NOW)
    issues = {
        "gi-1": {"id": "gi-1", "title": "jsonrpc 500", "status": "open", "bead": "b1",
                 "evidence": ["ERROR: [#-#-#T#:#:#+#:#] call_jsonrpc failed: # Server Error for url: http://gaia-mcp:#/jsonrpc (+1 more)"]},
        "gi-2": {"id": "gi-2", "title": "topic cache", "status": "open", "bead": "b2",
                 "evidence": ["WARNING: No existing topic cache found at /knowledge/system_reference/topic_cache.json."]},
        "gi-3": {"id": "gi-3", "title": "a judgment", "status": "open", "bead": "b3",
                 "evidence": ["intent chat | tool routing fired (intent chat) | ran: web"]},
    }
    from gaia_common.utils import issue_ledger as L
    monkeypatch.setattr(L, "issues", lambda base=None: issues)
    rec = {r["id"]: r for r in S.issue_recurrence(sigs)}
    assert rec["gi-1"]["still_seen"] is False
    assert rec["gi-2"]["still_seen"] is True and rec["gi-2"]["last24"] == 12
    assert "gi-3" not in rec


def test_run_keeps_the_last_part_a_source_could_not_give(tmp_path, monkeypatch):
    out = tmp_path / "digest.json"
    out.write_text(json.dumps({"gear_shifts": [{"at": "x"}], "doctor": {"active": ["a"]}, "issues": []}))
    monkeypatch.setattr(S, "build", lambda: {"generated_at": "t", "window_days": 7, "services": [],
                                             "signatures": [], "gear_shifts": None, "doctor": None, "issues": None})
    S.run(out)
    d = json.loads(out.read_text())
    assert d["gear_shifts"] == [{"at": "x"}] and d["doctor"] == {"active": ["a"]}
