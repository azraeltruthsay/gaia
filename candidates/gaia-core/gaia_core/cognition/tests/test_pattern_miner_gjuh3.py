"""gjuh.3: the sleep-cycle pattern miner over the outcome ledger."""

import json
import uuid

from gaia_core.cognition import outcome_ledger, pattern_miner as pm

NOW = 1_800_000_000.0
DAY = 86400.0


def _pid():
    return str(uuid.uuid4())


def _exec(tool, action, ok, *, sid="web_1a2b3c4d", gate="passed", error="", age_days=1.0, pid=None):
    return {"ts": NOW - age_days * DAY, "kind": "tool_execution", "session_id": sid,
            "packet_id": pid or _pid(), "path": "routing", "tool": tool, "action": action,
            "gate": gate, "ok": ok, **({"error": error} if error else {})}


def _by_key(result, kind, *key):
    return [p for p in result["patterns"] if p["kind"] == kind and p["key"][: len(key)] == list(key)]


def test_scope_leaves_out_drills_and_tests():
    assert pm.scope({"session_id": "simon-20261201-x", "packet_id": _pid()}) == "drill"
    assert pm.scope({"session_id": "smoke-test-1234abcd", "packet_id": _pid()}) == "drill"
    assert pm.scope({"session_id": "s1", "packet_id": "p1"}) == "drill"        # a unit test's fake ids
    assert pm.scope({"session_id": "gaia_heartbeat_session", "packet_id": _pid()}) == "self"
    assert pm.scope({"session_id": "samvega_check", "packet_id": "samvega_check"}) == "self"
    assert pm.scope({"session_id": "discord_dm_42", "packet_id": _pid()}) == "person"


def test_failing_tool_becomes_a_fails_pattern_with_evidence():
    recs = [_exec("file", "read", False, gate="rejected") for _ in range(6)]
    recs += [_exec("file", "read", False, error="Path not allowed: /etc/x") for _ in range(3)]
    recs += [_exec("file", "read", True)]
    recs += [_exec("file", "read", False, sid="simon-1", gate="rejected") for _ in range(50)]   # drills don't count
    result = pm.mine(recs, now=NOW)
    (p,) = _by_key(result, "execution", "file", "read")
    assert p["n"] == 10 and p["who"] == "person"
    assert p["outcomes"] == {"rejected": 6, "failed": 3, "ok": 1}
    assert p["shape"] == "fails" and p["confidence"] > 0.5
    assert "1 of 10 succeeded" in p["statement"] and "the gate rejected 6" in p["statement"]
    assert "Path not allowed" in p["statement"]
    assert len(p["examples"]) == pm.EXAMPLES
    assert result["left_out_as_drills"] == 50


def test_authority_refusal_is_not_a_failure():
    recs = [_exec("study", "train", False, error="study(train) is only for Azrael, through Azrael's own account")
            for _ in range(8)]
    (p,) = _by_key(pm.mine(recs, now=NOW), "execution", "study", "train")
    assert p["outcomes"] == {"refused": 8}
    assert p["shape"] == "works"           # the check did its job; nothing to learn as a fault
    assert "8 refused by authority" in p["statement"]


def test_old_failures_fade_after_a_fix():
    # broken a month ago, working this week
    recs = [_exec("web", "fetch", False, error="boom", age_days=40) for _ in range(20)]
    recs += [_exec("web", "fetch", True, age_days=1) for _ in range(10)]
    (p,) = _by_key(pm.mine(recs, now=NOW), "execution", "web", "fetch")
    assert p["n"] == 30
    assert p["bad_rate"] < 0.4             # raw would be 0.67
    stale = [_exec("web", "fetch", False, age_days=120) for _ in range(20)]
    assert not _by_key(pm.mine(stale, now=NOW), "execution", "web", "fetch")   # faded out


def test_choice_joins_selection_to_its_execution():
    recs = []
    for i in range(5):
        pid = _pid()
        recs.append({"ts": NOW - DAY, "kind": "tool_selection", "session_id": "web_1a2b3c4d",
                     "packet_id": pid, "intent": "read_file", "path": "llm", "parsed": True,
                     "tool": "worldbuild", "request": f"read my notes {i}"})
        recs.append(_exec("worldbuild", "campaigns", False, gate="rejected", pid=pid))
    (p,) = _by_key(pm.mine(recs, now=NOW), "choice", "read_file", "worldbuild")
    assert "worked 0 of 5" in p["statement"]
    assert p["examples"][0]["text"].startswith("read my notes")


def test_lookups_disputes_and_unbacked_claims():
    recs, disputed = [], _pid()
    recs += [{"ts": NOW - DAY, "kind": "memory_lookup", "session_id": "web_1a2b3c4d", "packet_id": _pid(),
              "mode": "recall", "query": "q", "sources": ["kg"], "hits": {}, "grounded": False}
             for _ in range(9)]
    # a chat turn that searched nothing is not a miss
    recs += [{"ts": NOW - DAY, "kind": "memory_lookup", "session_id": "web_1a2b3c4d", "packet_id": _pid(),
              "mode": "recall", "query": "thanks!", "sources": [], "hits": {}, "grounded": False}
             for _ in range(30)]
    recs.append({"ts": NOW - DAY, "kind": "memory_lookup", "session_id": "web_1a2b3c4d",
                 "packet_id": disputed, "mode": "recall", "query": "q", "sources": ["kg"], "hits": {"kg": 1},
                 "grounded": True})
    recs.append({"ts": NOW - DAY / 2, "kind": "pushback", "session_id": "web_1a2b3c4d", "packet_id": _pid(),
                 "refers_to": disputed, "text": "No, that was Tuesday"})
    recs.append({"ts": NOW - DAY, "kind": "unbacked_claim", "session_id": "web_1a2b3c4d", "packet_id": _pid(),
                 "claims": ["I've noted"], "request": "remember this"})
    result = pm.mine(recs, now=NOW)
    (lk,) = _by_key(result, "lookup", "recall")
    assert "found something 1 of 10 searches (nothing at all 9); 30 more searched nothing" in lk["statement"]
    assert lk["outcomes"]["skipped"] == 30 and lk["bad_rate"] < 0.3
    (dp,) = _by_key(result, "disputed", "recall lookup")
    assert dp["n"] == 1 and "No, that was Tuesday" in dp["examples"][0]["text"]
    (ub,) = _by_key(result, "unbacked", "i've noted")
    assert "with no write behind it" in ub["statement"]


def test_statements_are_facts_not_advice():
    recs = [_exec("file", "read", False, gate="rejected") for _ in range(6)]
    for p in pm.mine(recs, now=NOW)["patterns"]:
        low = p["statement"].lower()
        assert not any(w in low for w in ("should", "must", "always", "never", "try "))


def test_run_writes_beside_the_scratch_ledger(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("OUTCOME_LEDGER_PATH", str(ledger))
    monkeypatch.delenv("OUTCOME_PATTERNS_PATH", raising=False)
    ledger.write_text("".join(json.dumps(_exec("web", "search", True, age_days=0.1)) + "\n" for _ in range(5))
                      + "not json\n")
    out = pm.run(now=NOW)
    assert out["patterns"] == 1 and out["path"] == str(tmp_path / "patterns.json")
    data = json.loads((tmp_path / "patterns.json").read_text())
    assert data["patterns"][0]["shape"] == "works"
    assert outcome_ledger.ledger_path() == str(ledger)


def test_run_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk gone")
    monkeypatch.setattr(pm, "mine", boom)
    assert "error" in pm.run(now=NOW)


def test_error_class_collapses_variants_keeps_short_names():
    a = pm.error_class("HTTPConnectionPool(host='gaia-mcp', port=8765): Max retries exceeded with url: /jsonrpc")
    b = pm.error_class("HTTPConnectionPool(host='gaia-mcp', port=8766): Max retries exceeded with url: /jsonrpc")
    assert a == b
    assert "'status'" in pm.error_class("Unknown action 'status' for domain 'introspect'")


# ── failures become issues (gjuh -> a0aw self-repair) ──

def _failing(tmp_path, monkeypatch, n=6, age_days=1.0, error="Unknown action 'status' for domain 'introspect'"):
    ledger = tmp_path / "ledger.jsonl"
    recs = [_exec("introspect", "status", False, error=error, age_days=age_days) for _ in range(n)]
    ledger.write_text("".join(json.dumps(r) + "\n" for r in recs))
    monkeypatch.setenv("OUTCOME_LEDGER_PATH", str(ledger))
    monkeypatch.setenv("GAIA_ISSUES_DIR", str(tmp_path / "issues"))
    return recs


def test_recent_tool_error_is_filed_once_with_ledger_evidence(tmp_path, monkeypatch):
    from gaia_common.utils import issue_ledger as L
    recs = _failing(tmp_path, monkeypatch)
    result = pm.mine(recs, now=NOW)
    filed = pm.file_issues(result, recs, now=NOW)
    assert len(filed) == 1 and not filed[0]["duplicate"]
    (issue,) = L.issues().values()
    assert issue["title"].startswith("introspect(status) keeps failing: Unknown action 'status'")
    assert issue["source"] == L.OUTCOME_LEDGER_SOURCE
    assert all(issue["evidence_verified"]) and len(issue["evidence"]) == pm.ISSUE_EVIDENCE
    assert "session_id" not in issue["evidence"][0]
    assert pm.file_issues(result, recs, now=NOW) == []          # never twice for one pattern


def test_old_or_refused_failures_are_not_filed(tmp_path, monkeypatch):
    recs = _failing(tmp_path, monkeypatch, age_days=20)
    assert pm.file_issues(pm.mine(recs, now=NOW), recs, now=NOW) == []
    recs = _failing(tmp_path, monkeypatch, error="study(train) is only for Azrael, through Azrael's own account")
    assert pm.file_issues(pm.mine(recs, now=NOW), recs, now=NOW) == []


def test_forged_ledger_evidence_is_refused(tmp_path, monkeypatch):
    from gaia_common.utils import issue_ledger as L
    _failing(tmp_path, monkeypatch)
    fake = L.outcome_evidence_line({"ts": NOW, "kind": "tool_execution", "packet_id": "x", "tool": "file",
                                    "action": "read", "ok": False, "error": "made up"})
    res = L.file_issue("file(read) fails", "made up", [fake], source=L.OUTCOME_LEDGER_SOURCE)
    assert not res["ok"]


def test_long_error_still_verifies(tmp_path, monkeypatch):
    from gaia_common.utils import issue_ledger as L
    recs = _failing(tmp_path, monkeypatch, error="HTTP 500 from gaia-mcp: " + "trace " * 120)
    assert len(pm.file_issues(pm.mine(recs, now=NOW), recs, now=NOW)) == 1
    (issue,) = L.issues().values()
    assert all(issue["evidence_verified"])
