"""2o3b: the doctor reports how often outbound calls were blocked or trimmed."""
import json

import doctor


def test_counts_are_read_from_the_stats_file(tmp_path, monkeypatch):
    p = tmp_path / "outbound.json"
    p.write_text(json.dumps({"blocked": 3, "redacted": 1, "by_kind": {"person": 2, "secret": 2}}))
    monkeypatch.setenv("OUTBOUND_PRIVACY_STATS", str(p))
    got = doctor._read_outbound_privacy_safe()
    assert got["blocked"] == 3 and got["redacted"] == 1 and got["by_kind"]["person"] == 2


def test_no_file_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("OUTBOUND_PRIVACY_STATS", str(tmp_path / "missing.json"))
    assert doctor._read_outbound_privacy_safe() is None
