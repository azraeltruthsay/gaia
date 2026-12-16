"""Talk to her from the terminal (k4vi step 2).

A bare `gaia` opens a conversation; `gaia chat "..."` sends one message and
prints her reply. Her reply streams in as she writes it.

Who you are comes from the channel, never the words: each message is signed
with the key only the operator's user can read (~/.gaia/secrets/gaia_cli_key).
gaia-core checks the signature (gaia_core/utils/cli_auth.py) and only then
treats the message as the operator's. Without the key you talk to her as
someone, and she treats you that way.
"""
from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional

from . import out
from .probe import endpoint
from .registry import Arg, command

KEY_PATHS = [os.environ.get("GAIA_CLI_KEY", ""), "~/.gaia/secrets/gaia_cli_key"]
FILE_LIMIT = 20000     # characters of one @file
HISTORY = "~/.local/state/gaia/history"


# ── who is speaking ─────────────────────────────────────────────────

def load_key(paths: Iterable[str] = KEY_PATHS) -> Optional[bytes]:
    for p in paths:
        if not p:
            continue
        try:
            with open(os.path.expanduser(p), "rb") as fh:
                key = fh.read().strip()
        except OSError:
            continue
        if len(key) >= 32:
            return key
    return None


def signed(key: Optional[bytes], session_id: str, prompt: str, now: Optional[float] = None) -> Optional[dict]:
    """The signature gaia-core checks; the same bytes as cli_auth.message."""
    if not key:
        return None
    ts = int(time.time() if now is None else now)
    msg = f"gaia-cli/v1\n{ts}\n{session_id}\n{prompt}".encode("utf-8")
    return {"ts": ts, "sig": hmac.new(key, msg, hashlib.sha256).hexdigest()}


def default_session() -> str:
    return f"cli_{re.sub(r'[^A-Za-z0-9_-]', '', getpass.getuser()) or 'user'}"


# ── @file ───────────────────────────────────────────────────────────

_AT = re.compile(r"(?<![\w@])@((?:~|\.{1,2})?/?[\w./-]*[\w-])")


def with_files(text: str, read: Callable[[str], str] = None) -> tuple:
    """Each @path in the message brings that file's text along, after the
    message, fenced and named. Returns (prompt, files attached, problems)."""
    read = read or (lambda p: open(p, encoding="utf-8", errors="replace").read())
    files, problems, seen = [], [], set()
    for m in _AT.finditer(text):
        path = m.group(1)
        full = os.path.expanduser(path)
        if path in seen or not os.path.isfile(full):
            if path not in seen and ("/" in path or "." in path):
                problems.append(f"@{path}: no such file")
            seen.add(path)
            continue
        seen.add(path)
        try:
            body = read(full)
        except OSError as e:
            problems.append(f"@{path}: {e.strerror or e}")
            continue
        cut = len(body) > FILE_LIMIT
        body = body[:FILE_LIMIT]
        note = f" (first {FILE_LIMIT} characters)" if cut else ""
        files.append(f"--- {path}{note} ---\n```\n{body}\n```")
    if not files:
        return text, 0, problems
    return text + "\n\n" + "\n\n".join(files), len(files), problems


# ── one turn ────────────────────────────────────────────────────────

def packet(prompt: str, session_id: str, auth: Optional[dict]) -> dict:
    meta = {"source": "cli", "terminal_user": getpass.getuser()}
    if auth:
        meta["cli_auth"] = auth
    return {
        "version": "v0.4",
        "header": {
            "session_id": session_id,
            "packet_id": f"cli_{uuid.uuid4().hex[:12]}",
            "persona": {"persona_id": "gaia", "role": "assistant"},
            "origin": "user",
            "output_routing": {
                "primary": {"destination": "cli", "channel_id": "terminal", "metadata": meta},
                "addressed_to_gaia": True,
                "source_destination": "cli",
            },
        },
        "content": {"original_prompt": prompt},
        "governance": {"security_scan": {"ran": False, "passed": True, "injection_score": 0.0}},
    }


def stream_lines(url: str, body: dict, timeout: float = 900) -> Iterator[str]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Accept": "application/x-ndjson"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                yield line


@dataclass
class Turn:
    text: str = ""            # what she said, as it stands at the end
    tools: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    packet: Optional[dict] = None


class Printer:
    """Shows a turn's events as they come: her words, tools she uses, a quiet
    dot while she works, and a note when she takes words back."""

    def __init__(self, write: Callable[[str], None] = None, tty: bool = None):
        self.write = write or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        self.tty = sys.stdout.isatty() if tty is None else tty
        self.col = 0          # characters on the current line
        self.working = False

    def _newline(self):
        if self.col:
            self.write("\n")
            self.col = 0

    def _quiet(self, s: str):
        self._end_working()
        self._newline()
        self.write(out.paint(s, "dim") + "\n")

    def _end_working(self):
        if self.working:
            self.write("\n")
            self.working = False
            self.col = 0

    def event(self, ev: dict, turn: Turn):
        kind = ev.get("type")
        if kind == "token":
            v = str(ev.get("value") or "")
            if v:
                self._end_working()
                self.write(v)
                turn.text += v
                self.col = 0 if v.endswith("\n") else self.col + len(v)
        elif kind == "retract":
            if turn.text.strip():
                self._quiet("[she took that back]")
            turn.text = ""
        elif kind == "flush":
            self._newline()
        elif kind == "tool_status":
            name = ".".join(x for x in (ev.get("tool"), ev.get("action")) if x)
            state = ev.get("state") or ""
            turn.tools.append(f"{name} {state}".strip())
            self._quiet(f"· {name or 'a tool'}: {state}")
        elif kind == "working":
            if self.tty:
                if not self.working:
                    self._newline()
                    self.write(out.paint("· working", "dim"))
                    self.working = True
                    self.col = 1
                else:
                    self.write(out.paint(".", "dim"))
        elif kind == "status":
            v = ev.get("value")
            if v == "waking":
                self._quiet(f"· waking her ({ev.get('waited_s', 0)} s)")
            elif v == "awake":
                self._quiet("· awake")
        elif kind == "error":
            turn.errors.append(str(ev.get("value")))
            self._end_working()
            self._newline()
            self.write(out.paint(f"error: {ev.get('value')}", "red") + "\n")
        elif kind == "packet":
            turn.packet = ev.get("value")
        elif kind == "reply_done":
            pass

    def done(self):
        self._end_working()
        self._newline()


def send(ctx, prompt: str, session_id: str, key: Optional[bytes], printer: Printer = None,
         lines: Callable[[str, dict], Iterable[str]] = None) -> Turn:
    printer = printer or Printer()
    lines = lines or stream_lines
    url = endpoint("core") + "/process_packet"
    turn = Turn()
    try:
        for line in lines(url, packet(prompt, session_id, signed(key, session_id, prompt))):
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict):
                printer.event(ev, turn)
    except urllib.error.HTTPError as e:
        turn.errors.append(f"gaia-core answered HTTP {e.code}")
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        turn.errors.append(f"can't reach gaia-core ({reason}); try `gaia rescue`")
    printer.done()
    for msg in turn.errors:
        if msg.startswith(("can't reach gaia-core", "gaia-core answered")):
            sys.stderr.write(out.paint(msg, "red") + "\n")
    return turn


# ── the conversation ────────────────────────────────────────────────

SLASH = {
    "/help": "these commands",
    "/exit": "leave (also /quit, Ctrl-D)",
    "/new": "start a new conversation",
    "/session": "show this conversation's name, or /session NAME to switch",
    "/who": "who she hears you as, and why",
    "/status": "the same as `gaia status`",
    "/gear": "the same as `gaia gear`",
}


def who_line(key: Optional[bytes]) -> str:
    if key:
        return "you speak as the operator: your messages are signed with your gaia key"
    return ("you speak as someone: no gaia key here (~/.gaia/secrets/gaia_cli_key), "
            "so she can't tell it's you")


def _readline(history: str):
    try:
        import readline
    except ImportError:
        return None
    path = os.path.expanduser(history)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        readline.read_history_file(path)
    except OSError:
        pass
    readline.set_history_length(2000)
    words = sorted(SLASH) + ["/quit"]

    def complete(text, state):
        hits = [w for w in words if w.startswith(text)] if text.startswith("/") else []
        if not hits and text.startswith("@"):
            import glob
            base = os.path.expanduser(text[1:])
            hits = ["@" + (p + "/" if os.path.isdir(p) else p) for p in sorted(glob.glob(base + "*"))]
        return hits[state] if state < len(hits) else None
    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")
    return lambda: readline.write_history_file(path)


def converse(ctx, session_id: str, key: Optional[bytes], read: Callable[[str], str] = input,
             history: str = HISTORY) -> int:
    from .commands import gear as gear_cmd, status as status_cmd
    save = _readline(history) if read is input else None
    print(out.paint("gaia", "bold") + out.paint(f" · conversation {session_id}", "dim"))
    print(out.paint(who_line(key), "dim"))
    print(out.paint("/help for commands, @file to bring a file along, Ctrl-D to leave", "dim"))
    prompt = out.paint("you ▸ ", "cyan") if sys.stdout.isatty() else "you > "
    try:
        while True:
            try:
                line = read(prompt).strip()
            except EOFError:
                print()
                return 0
            except KeyboardInterrupt:
                print()
                continue
            if not line:
                continue
            if line.startswith("/") and not line.startswith("//"):
                word, _, rest = line.partition(" ")
                if word in ("/exit", "/quit"):
                    return 0
                if word == "/help":
                    for w, what in SLASH.items():
                        print(f"  {w:<9} {what}")
                    print("  @path    bring that file's text along with your message")
                    print("  //…      send a message that starts with /")
                elif word == "/new":
                    session_id = f"{default_session()}_{time.strftime('%Y%m%d-%H%M%S')}"
                    print(out.paint(f"new conversation {session_id}", "dim"))
                elif word == "/session":
                    if rest.strip():
                        session_id = rest.strip()
                    print(out.paint(f"conversation {session_id}", "dim"))
                elif word == "/who":
                    print(who_line(key))
                elif word == "/status":
                    status_cmd(_Args(), ctx)
                elif word == "/gear":
                    gear_cmd(_Args(), ctx)
                else:
                    print(out.paint(f"no command {word}; /help lists them", "yellow"))
                continue
            if line.startswith("//"):
                line = line[1:]
            text, n, problems = with_files(line)
            for p in problems:
                print(out.paint(p, "yellow"))
            if n:
                print(out.paint(f"· bringing {n} file{'s' if n > 1 else ''} along", "dim"))
            try:
                turn = send(ctx, text, session_id, key)
            except KeyboardInterrupt:
                print(out.paint("\n[stopped listening; she may still finish the reply]", "dim"))
                continue
            if not turn.text.strip() and not turn.errors:
                print(out.paint("(no reply)", "dim"))
    finally:
        if save:
            try:
                save()
            except OSError:
                pass


class _Args:
    all = False


# ── the commands ────────────────────────────────────────────────────

@command("chat", summary="Talk to her",
         description=("Opens a conversation with GAIA in the terminal, or with a MESSAGE sends just that "
                      "and prints her reply. A bare `gaia` does the same as `gaia chat`. Her reply streams "
                      "in as she writes it; tools she uses show as quiet lines. Write @path to bring a "
                      "file's text along. Messages are signed with your gaia key "
                      "(~/.gaia/secrets/gaia_cli_key), so she knows it's you; without it you are someone. "
                      "A message can also come on standard input."),
         args=[Arg("message", help="what to say; leave out for a conversation", metavar="MESSAGE",
                   optional=True, many=True),
               Arg("--session", short="-s", help="the conversation to talk in (default cli_USER)",
                   metavar="NAME"),
               Arg("--new", flag=True, help="start a new conversation")],
         examples=[("gaia", "talk to her"),
                   ("gaia chat 'what gear are you in?'", "one question, one reply"),
                   ("gaia chat 'what does this do? @gaia_cli/chat.py'", "bring a file along"),
                   ("git diff | gaia chat 'review this'", "send what a command prints")],
         see_also=["status", "safety"])
def chat(args, ctx) -> int:
    key = load_key()
    session_id = args.session or default_session()
    if args.new:
        session_id = f"{session_id}_{time.strftime('%Y%m%d-%H%M%S')}"
    words = " ".join(args.message or []).strip()
    piped = "" if sys.stdin.isatty() else sys.stdin.read()
    if not words and not piped:
        if not sys.stdin.isatty():
            sys.stderr.write("gaia chat: nothing to say (empty input)\n")
            return 2
        return converse(ctx, session_id, key)
    text = words + (("\n\n" + piped.rstrip()) if piped.strip() else "") if words else piped.rstrip()
    text, _n, problems = with_files(text)
    for p in problems:
        sys.stderr.write(p + "\n")
    quiet = Printer(write=lambda s: None, tty=False) if ctx.json else None
    turn = send(ctx, text, session_id, key, printer=quiet)
    if ctx.json:
        out.emit_json({"session": session_id, "operator": bool(key), "reply": turn.text,
                       "tools": turn.tools, "errors": turn.errors})
    return 1 if turn.errors and not turn.text.strip() else 0


@command("whoami", summary="Who she hears you as",
         description=("Says whether this terminal can sign messages with the gaia key, which is how she "
                      "knows a message is the operator's. The key is ~/.gaia/secrets/gaia_cli_key, readable "
                      "only by your user; gaia-core holds the same key as a Docker secret. Nothing is sent."),
         examples=[("gaia whoami", "check before talking")],
         see_also=["chat", "safety"])
def whoami(args, ctx) -> int:
    key = load_key()
    if ctx.json:
        out.emit_json({"operator": bool(key), "session": default_session()})
        return 0
    print(who_line(key))
    return 0
