"""k4vi step 2: talking to her from the terminal."""
import hashlib
import hmac
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gaia_cli import chat  # noqa: E402
from gaia_cli.main import Context  # noqa: E402

KEY = b"k" * 64


def _ev(*events):
    return [json.dumps(e) for e in events]


def run(events, prompt="hi", key=KEY, session="cli_dana"):
    sent, shown = [], []

    def lines(url, body):
        sent.append((url, body))
        return iter(events)
    printer = chat.Printer(write=shown.append, tty=True)
    turn = chat.send(Context(), prompt, session, key, printer=printer, lines=lines)
    return turn, "".join(shown), sent


def test_the_signature_is_what_gaia_core_checks():
    a = chat.signed(KEY, "cli_dana", "hello", now=1000)
    want = hmac.new(KEY, b"gaia-cli/v1\n1000\ncli_dana\nhello", hashlib.sha256).hexdigest()
    assert a == {"ts": 1000, "sig": want}
    assert chat.signed(None, "cli_dana", "hello") is None


def test_the_packet_says_cli_and_carries_the_signature_only_with_a_key():
    _, _, sent = run(_ev({"type": "reply_done"}))
    url, body = sent[0]
    assert url.endswith(":6415/process_packet")
    routing = body["header"]["output_routing"]
    assert routing["source_destination"] == "cli" and routing["primary"]["destination"] == "cli"
    assert routing["primary"]["metadata"]["cli_auth"]["sig"]
    _, _, sent = run(_ev({"type": "reply_done"}), key=None)
    assert "cli_auth" not in sent[0][1]["header"]["output_routing"]["primary"]["metadata"]


def test_her_reply_streams_and_tools_show_quietly():
    turn, shown, _ = run(_ev({"type": "status", "value": "waking", "waited_s": 4},
                             {"type": "token", "value": "Let me "},
                             {"type": "retract"},
                             {"type": "tool_status", "tool": "web", "action": "search", "state": "calling"},
                             {"type": "flush"},
                             {"type": "working"}, {"type": "working"},
                             {"type": "token", "value": "It's sunny."},
                             {"type": "packet", "value": {"x": 1}},
                             {"type": "reply_done"}))
    assert turn.text == "It's sunny." and turn.tools == ["web.search calling"] and turn.packet == {"x": 1}
    assert "waking her (4 s)" in shown and "[she took that back]" in shown and "web.search: calling" in shown
    assert shown.endswith("It's sunny.\n")


def test_core_down_says_so(capsys):
    import urllib.error

    def lines(url, body):
        raise urllib.error.URLError("Connection refused")
    turn = chat.send(Context(), "hi", "s", KEY, printer=chat.Printer(write=lambda s: None), lines=lines)
    assert turn.errors and "gaia rescue" in capsys.readouterr().err


def test_at_file_brings_the_text_along(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("line one")
    text, n, problems = chat.with_files(f"look at @{f} and @{tmp_path}/nope.py, mail me@example.com")
    assert n == 1 and "line one" in text and text.startswith("look at")
    assert problems == [f"@{tmp_path}/nope.py: no such file"]
    big = tmp_path / "big.txt"
    big.write_text("x" * (chat.FILE_LIMIT + 10))
    text, n, _ = chat.with_files(f"@{big}")
    assert "first 20000 characters" in text


def test_a_conversation_with_slash_commands(capsys):
    said = iter(["/who", "/session other", "/nope", "/exit"])
    assert chat.converse(Context(), "cli_dana", KEY, read=lambda p: next(said)) == 0
    shown = capsys.readouterr().out
    assert "operator" in shown and "conversation other" in shown and "no command /nope" in shown


def test_without_a_key_she_hears_someone(tmp_path):
    assert chat.load_key([str(tmp_path / "none")]) is None
    (tmp_path / "short").write_text("abc")
    assert chat.load_key([str(tmp_path / "short")]) is None
    assert "someone" in chat.who_line(None)
