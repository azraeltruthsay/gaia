"""Log window: old daily log indexes are closed (kept on disk), never deleted."""
import io
import json
from datetime import date
from unittest.mock import patch

import doctor


def _run(rows, open_days=30):
    calls = []

    def fake_urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        calls.append((getattr(req, "method", "GET") if not isinstance(req, str) else "GET", url))
        if "_cat/indices" in url:
            return io.BytesIO(json.dumps(rows).encode())
        return io.BytesIO(b"{}")

    with patch.object(doctor, "urlopen", side_effect=fake_urlopen), \
         patch.object(doctor, "LOG_OPEN_DAYS", open_days):
        out = doctor._close_old_log_indexes(today=date(2026, 12, 2))
    return out, calls


def test_closes_only_open_indexes_past_the_window():
    rows = [{"index": "gaia-logs-2026.03.14", "status": "open"},
            {"index": "gaia-logs-2026.11.01", "status": "open"},   # 31 days: closed
            {"index": "gaia-logs-2026.11.02", "status": "open"},   # 30 days: kept
            {"index": "gaia-logs-2026.12.02", "status": "open"},
            {"index": "gaia-logs-2026.02.01", "status": "close"},
            {"index": "gaia-logs-weird", "status": "open"}]
    out, calls = _run(rows)
    assert out["ok"] and out["closed"] == ["gaia-logs-2026.03.14", "gaia-logs-2026.11.01"]
    posts = [u for m, u in calls if m == "POST"]
    assert posts == ["http://elasticsearch:9200/gaia-logs-2026.03.14,gaia-logs-2026.11.01/_close"]
    assert not any("_delete" in u or m == "DELETE" for m, u in calls)


def test_off_and_unreachable():
    assert _run([], open_days=0)[0] == {"ok": True, "disabled": True}
    with patch.object(doctor, "urlopen", side_effect=OSError("down")):
        assert doctor._close_old_log_indexes()["ok"] is False
