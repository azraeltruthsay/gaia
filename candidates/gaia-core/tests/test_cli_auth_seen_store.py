"""A signed CLI message is accepted once, also across a restart: the used
signatures are kept on disk. Made-up key."""
import time

from gaia_core.utils import cli_auth

KEY = b"made-up-cli-key-0123456789abcdef-xyz"


def test_used_signature_is_refused_after_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_auth, "SEEN_PATH", str(tmp_path / "seen.json"))
    monkeypatch.setattr(cli_auth, "_SEEN", {})
    now = time.time()
    auth = {"ts": int(now), "sig": cli_auth.sign(KEY, int(now), "s1", "hello")}
    assert cli_auth.verify(auth, "s1", "hello", now=now, key=KEY)
    assert not cli_auth.verify(auth, "s1", "hello", now=now, key=KEY)
    cli_auth._SEEN.clear()                       # a new process: memory is empty
    assert not cli_auth.verify(auth, "s1", "hello", now=now + 1, key=KEY)
    fresh = {"ts": int(now), "sig": cli_auth.sign(KEY, int(now), "s1", "again")}
    assert cli_auth.verify(fresh, "s1", "again", now=now, key=KEY)


def test_unwritable_store_still_refuses_in_process(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(cli_auth, "SEEN_PATH", str(blocker / "sub" / "seen.json"))
    monkeypatch.setattr(cli_auth, "_SEEN", {})
    now = time.time()
    auth = {"ts": int(now), "sig": cli_auth.sign(KEY, int(now), "s2", "hi")}
    assert cli_auth.verify(auth, "s2", "hi", now=now, key=KEY)
    assert not cli_auth.verify(auth, "s2", "hi", now=now, key=KEY)
