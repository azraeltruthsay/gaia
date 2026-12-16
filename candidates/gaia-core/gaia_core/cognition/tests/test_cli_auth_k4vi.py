"""k4vi: a gaia CLI message is the operator's only when its signature checks."""
import time

from gaia_core.cognition.told_facts import speaker
from gaia_core.utils import cli_auth

KEY = b"k" * 64


def _auth(session="cli_dana", prompt="hello", ts=None, key=KEY):
    ts = int(time.time()) if ts is None else ts
    return {"ts": ts, "sig": cli_auth.sign(key, ts, session, prompt)}


def test_a_good_signature_checks_once():
    a = _auth()
    assert cli_auth.verify(a, "cli_dana", "hello", key=KEY)
    assert not cli_auth.verify(a, "cli_dana", "hello", key=KEY)     # sent again: refused


def test_the_signature_is_bound_to_message_session_and_key():
    assert not cli_auth.verify(_auth(), "cli_dana", "hello!", key=KEY)
    assert not cli_auth.verify(_auth(prompt="x1"), "web_other", "x1", key=KEY)
    assert not cli_auth.verify(_auth(prompt="x2", key=b"z" * 64), "cli_dana", "x2", key=KEY)


def test_an_old_signature_or_none_fails():
    assert not cli_auth.verify(_auth(prompt="old", ts=int(time.time()) - 3600), "cli_dana", "old", key=KEY)
    for bad in (None, {}, {"ts": "x", "sig": "y"}, "sig", {"ts": 1, "sig": None}):
        assert not cli_auth.verify(bad, "cli_dana", "hello", key=KEY)


def test_no_key_mounted_means_no_one_is_verified(monkeypatch, tmp_path):
    monkeypatch.setattr(cli_auth, "KEY_PATH", str(tmp_path / "missing"))
    assert not cli_auth.verify(_auth(prompt="nokey"), "cli_dana", "nokey")


def test_the_cli_speaker_is_the_operator_only_when_verified(monkeypatch):
    monkeypatch.setenv("GAIA_OPERATOR_NAME", "Azrael")
    assert speaker("cli", "s1", {"cli_verified": True})["operator"] is True
    for meta in ({}, {"cli_verified": "yes"}, {"cli_verified": False, "author_name": "Azrael"}):
        who = speaker("cli", "s1", meta)
        assert not who.get("operator")
    assert speaker("cli", "s1", {})["where"] == "in the terminal (gaia)"
