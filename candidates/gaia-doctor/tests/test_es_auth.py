"""Elasticsearch calls carry the sign-in header when a password file is present."""
import base64
import io
import json
from unittest.mock import patch

import doctor


def _capture(fn, *args, **kwargs):
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(req)
        if "_cat/indices" in req.full_url:
            return io.BytesIO(json.dumps([{"index": "gaia-logs-2020.01.01", "status": "open"}]).encode())
        return io.BytesIO(b"{}")

    with patch.object(doctor, "urlopen", side_effect=fake_urlopen):
        fn(*args, **kwargs)
    return seen


def test_header_from_password_file(tmp_path):
    pw = tmp_path / "pw"
    pw.write_text("madeuptestpassword123\n")
    with patch.object(doctor, "ES_PASSWORD_FILE", str(pw)), \
         patch.object(doctor, "ES_USERNAME", "testuser"):
        reqs = _capture(doctor._es_health) + _capture(doctor._es_query, {"query": {}}) \
            + _capture(doctor._close_old_log_indexes)
    want = "Basic " + base64.b64encode(b"testuser:madeuptestpassword123").decode()
    assert len(reqs) == 4   # health, search, list indexes, close
    assert all(r.get_header("Authorization") == want for r in reqs)
    search = reqs[1]
    assert search.get_method() == "POST" and search.get_header("Content-type") == "application/json"


def test_no_header_without_password_file(tmp_path):
    with patch.object(doctor, "ES_PASSWORD_FILE", str(tmp_path / "missing")):
        reqs = _capture(doctor._es_health)
    assert reqs and reqs[0].get_header("Authorization") is None


def test_empty_password_file_sends_no_header(tmp_path):
    pw = tmp_path / "pw"
    pw.write_text("\n")
    with patch.object(doctor, "ES_PASSWORD_FILE", str(pw)):
        assert doctor._es_auth_header() == {}
