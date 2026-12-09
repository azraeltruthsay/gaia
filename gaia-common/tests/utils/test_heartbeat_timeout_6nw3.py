"""6nw3: the time-check canary waits out a request already in flight."""

import json

from gaia_common.utils import heartbeat_time_check as H


def test_canary_uses_check_timeout(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "x"}}]}).encode()

    def fake_urlopen(req, timeout):
        seen["timeout"] = timeout
        return Resp()

    monkeypatch.setattr(H, "urlopen", fake_urlopen)
    H.run_time_check("http://core:8092")
    assert seen["timeout"] == H.CHECK_TIMEOUT >= 45


def test_judged_against_the_time_she_was_told():
    """A reply that waited behind a sleep task is not drift: she can only know
    the time in her prompt ("claimed 8:05, actual 8:08", 2026-12-07)."""
    from datetime import datetime

    told = datetime(2026, 12, 7, 8, 5)
    v = H.validate_time_response("8:05 AM.", told=told)
    assert v["valid"] and v["drift_minutes"] == 0
    assert not H.validate_time_response("8:09 AM", told=told)["valid"]


def test_time_formats():
    for text in ("9:44 AM.", "09:44 am", "9:44 a.m.", "It's 9:44 A.M. PST"):
        assert H._extract_time_from_response(text) == (9, 44), text
    assert H._extract_time_from_response("9:44 p.m.") == (21, 44)
    assert H._extract_time_from_response("12:05 AM") == (0, 5)
    assert H._extract_time_from_response("nine forty-four") is None


def test_a_24_hour_time_is_read():
    from datetime import datetime
    told = datetime(2026, 12, 9, 6, 59)
    r = H.validate_time_response("06:59 — a good time to start the day. What can I do for you?", told=told)
    assert r["valid"] and r["claimed_time"] == "6:59 AM"
    assert H._extract_time_from_response("It's 18:05 now") == (18, 5)
    # a bare time is read in the half of the day nearer the one she was told
    assert H.validate_time_response("It's 7:00", told=datetime(2026, 12, 9, 19, 1))["valid"]
    assert not H.validate_time_response("It's 7:30", told=datetime(2026, 12, 9, 19, 1))["valid"]
    assert H._extract_time_from_response("12:00:01") is None
