"""n89x live check: with the open document unreachable, she said "I searched
it and didn't find it", though nothing was read."""
import json
import time

from gaia_core.cognition import drive_nav


def _open(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    p = drive_nav._state_path("discord_channel_1")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"name": "Manual.pdf", "url": "https://example.invalid/doc", "at": time.time()}))


def test_a_failed_fetch_isnt_reported_as_a_search(tmp_path, monkeypatch):
    _open(tmp_path, monkeypatch)
    out = drive_nav.find_in_open_doc("what's on page 12?", "discord_channel_1",
                                     lambda *a, **k: {"ok": False, "error": "HTTP 404"})
    assert "couldn't open" in out and "didn't find" not in out


def test_a_search_with_no_match_still_says_so(tmp_path, monkeypatch):
    _open(tmp_path, monkeypatch)
    out = drive_nav.find_in_open_doc("what's on page 12?", "discord_channel_1",
                                     lambda *a, **k: {"content": "Manual.pdf: 40 pages. Nothing on any page matches '12'."})
    assert "didn't find" in out


def test_a_match_is_quoted(tmp_path, monkeypatch):
    _open(tmp_path, monkeypatch)
    out = drive_nav.find_in_open_doc("what's on page 12?", "discord_channel_1",
                                     lambda *a, **k: {"content": "Manual.pdf: the pages that match:\n\n--- page 12 ---\nLamp care."})
    assert "page 12" in out and "Lamp care." in out
