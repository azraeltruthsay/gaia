"""gjuh.10: repeats counted, patterns grouped, a ready view."""
import json
from datetime import datetime, timezone

import pytest

from gaia_common.utils import samvega_ledger as L


@pytest.fixture
def sv(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMVEGA_DIR", str(tmp_path))
    return tmp_path


def _put(root, stem, **d):
    d.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    (root / f"{stem}.json").write_text(json.dumps(d))
    return root / f"{stem}.json"


def _today():
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def test_signature_ignores_quote_style_and_punctuation():
    a = {"trigger": "confidence_mismatch", "what_went_wrong": "The response failed to align with the user’s intent."}
    b = {"trigger": "confidence_mismatch", "what_went_wrong": "The response failed to align with the user's intent!"}
    assert L.signature(a) == L.signature(b)
    assert L.signature(dict(a, trigger="user_correction")) != L.signature(a)


def test_a_repeat_is_counted_not_written(sv):
    p = _put(sv, f"samvega_{_today()}_000001", trigger="confidence_mismatch", status="noted",
             what_went_wrong="Failed to align confidence.", weight=0.3)
    hit = L.merge_repeat({"trigger": "confidence_mismatch", "what_went_wrong": "failed to align confidence",
                          "weight": 0.6, "session_id": "s2"})
    assert hit == p
    d = json.loads(p.read_text())
    assert d["count"] == 2 and d["weight"] == 0.6 and d["occurrences"][0]["session_id"] == "s2"
    assert L.summary(p, d)["count"] == 2


def test_no_merge_into_fixed_old_or_other_triggers(sv):
    _put(sv, f"samvega_{_today()}_000001", trigger="confidence_mismatch", status="fixed", what_went_wrong="X went wrong")
    _put(sv, "samvega_20200101_000001", trigger="confidence_mismatch", status="noted", what_went_wrong="Y went wrong")
    assert L.merge_repeat({"trigger": "confidence_mismatch", "what_went_wrong": "X went wrong"}) is None
    assert L.merge_repeat({"trigger": "confidence_mismatch", "what_went_wrong": "Y went wrong"}) is None
    _put(sv, f"samvega_{_today()}_000002", trigger="cross_tier_audit", status="open", claim="Three.")
    assert L.merge_repeat({"trigger": "cross_tier_audit", "claim": "Three."}) is None


def test_patterns_group_across_archive(sv):
    (sv / "archive").mkdir()
    _put(sv, "samvega_20260301_000001", trigger="confidence_mismatch", what_went_wrong="Same thing.", count=3)
    _put(sv / "archive", "samvega_20260302_000001", trigger="confidence_mismatch", what_went_wrong="same thing")
    _put(sv, "samvega_20260303_000001", trigger="confidence_mismatch", what_went_wrong="Only once.")
    out = L.list_findings(status="patterns")
    assert out["total_patterns"] == 1
    g = out["patterns"][0]
    assert g["count"] == 4 and g["findings"] == 2 and "legacy (archived)" in g["statuses"]


def test_ready_skips_waiting_and_orders_by_weight_times_count(sv, monkeypatch):
    from gaia_common.utils import issue_ledger
    monkeypatch.setattr(issue_ledger, "issues", lambda *a, **k: {"gi-1": {"status": "open"}})
    _put(sv, "samvega_20261201_000001", trigger="cross_tier_audit", status="open", claim="a", weight=0.5)
    _put(sv, "samvega_20261201_000002", trigger="cross_tier_audit", status="open", claim="b", weight=0.3, count=3)
    _put(sv, "samvega_20261201_000003", trigger="cross_tier_audit", status="open", claim="c", weight=0.9, issue_id="gi-1")
    _put(sv, "samvega_20261201_000004", trigger="cross_tier_audit", status="noted", claim="d", weight=1.0)
    out = L.list_findings(status="ready")
    assert [f["claim"] for f in out["findings"]] == ["b", "a"]
    assert "1 waiting" in out["summary"]
