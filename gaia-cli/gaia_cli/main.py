"""gaia's entry point: global options, finding the command, its arguments."""
from __future__ import annotations

import argparse
import difflib
import os
import subprocess
import sys
from typing import List, Optional

from . import commands  # noqa: F401  - registers the commands
from . import docs
from .probe import Probe
from .registry import COMMANDS, TOPICS, Command, find, ordered


class Context:
    def __init__(self, probe: Optional[Probe] = None, json_out: bool = False):
        self.probe = probe or Probe()
        self.json = json_out

    def exec(self, argv: List[str]) -> int:
        """Run a command with the terminal: its output goes straight to you."""
        try:
            return subprocess.call(argv)
        except KeyboardInterrupt:
            return 130
        except OSError as e:
            print(f"couldn't run {argv[0]}: {e}", file=sys.stderr)
            return 126


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # our own words, and where to read more
        self.exit(2, f"gaia: {message}\n(see: gaia help {self.prog[5:]})\n")


def parser_for(c: Command) -> argparse.ArgumentParser:
    p = _Parser(prog=f"gaia {c.name}", add_help=False)
    for a in c.args:
        if a.positional:
            if a.complete == "commands":     # help takes the words of a command
                p.add_argument(a.name, nargs="*")
            else:
                p.add_argument(a.name, nargs="?" if a.optional else None, choices=list(a.choices) or None,
                               type=a.type)
            continue
        names = [x for x in (a.short, a.name) if x]
        dest = a.name.lstrip("-").replace("-", "_")
        if a.flag:
            p.add_argument(*names, dest=dest, action="store_true")
        else:
            p.add_argument(*names, dest=dest, default=a.default, type=a.type, metavar=a.metavar or None,
                           choices=list(a.choices) or None)
    p.add_argument("-h", "--help", action="store_true", dest="_help")
    return p


def main(argv: Optional[List[str]] = None, ctx: Optional[Context] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    json_out = False
    while argv and argv[0].startswith("--"):
        flag = argv.pop(0)
        if flag == "--json":
            json_out = True
        elif flag == "--no-color":
            os.environ["NO_COLOR"] = "1"
        elif flag in ("--help", "--version"):
            argv.insert(0, "help" if flag == "--help" else "version")
            break
        else:
            print(f"gaia: unknown option {flag} (see: gaia help)", file=sys.stderr)
            return 2
    ctx = ctx or Context(json_out=json_out)
    ctx.json = ctx.json or json_out

    if not argv:
        # Talking to her (a bare `gaia`) comes in the next step; until then, the map.
        print(docs.overview())
        return 0
    if argv[0] == "-h":
        argv[0] = "help"
    if argv[0] == "__complete":
        words = docs.complete_words(argv[1] if len(argv) > 1 else "", ctx)
        print("\n".join(words))
        return 0

    words = [w for w in argv if not w.startswith("-")]
    c = find(words[:2]) if words else None
    if c is None or argv[:len(c.path)] != list(c.path):
        known = [cmd.name for cmd in ordered()] + list(TOPICS)
        guess = difflib.get_close_matches(argv[0], known, n=3)
        print(f"gaia: no command '{argv[0]}'" + (f"; did you mean {' or '.join(guess)}?" if guess else "")
              + " (see: gaia help)", file=sys.stderr)
        return 2
    rest = argv[len(c.path):]
    if "-h" in rest or "--help" in rest:      # help wins over a missing argument
        print(docs.command_help(c))
        return 0
    args = parser_for(c).parse_args(rest)
    try:
        return int(c.run(args, ctx) or 0)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:   # `gaia ... | head`
        return 0


def run() -> None:
    sys.exit(main())


assert COMMANDS, "no commands registered"
