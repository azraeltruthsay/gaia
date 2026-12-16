"""Every command, described once.

The description is the single source the rest comes from: the argument parser,
`--help`, `gaia help`, the man pages, shell completion and the wiki reference.
So they can't drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Arg:
    """One argument. `name` is "service" for a positional, "--lines" for an
    option. `complete` names a completer (see docs.COMPLETERS), or gives
    choices."""
    name: str
    help: str
    metavar: str = ""
    default: object = None
    flag: bool = False                 # an option that takes no value
    short: str = ""                    # e.g. "-n"
    choices: Sequence[str] = ()
    complete: str = ""                 # "services", "topics", "shells", "commands"
    optional: bool = False             # a positional that may be left out
    many: bool = False                 # a positional that takes all the remaining words
    type: Callable = str

    @property
    def positional(self) -> bool:
        return not self.name.startswith("-")


@dataclass
class Command:
    path: Tuple[str, ...]              # ("gear",) or ("rescue", "status")
    summary: str                       # one line, no full stop
    description: str                   # paragraphs, plain text
    run: Callable                      # run(args, ctx) -> int
    args: List[Arg] = field(default_factory=list)
    examples: List[Tuple[str, str]] = field(default_factory=list)   # (command line, what it does)
    see_also: List[str] = field(default_factory=list)
    rescue: bool = False               # works with only Docker and files: no GAIA service needed
    changes_state: bool = False        # asks before it does anything

    @property
    def name(self) -> str:
        return " ".join(self.path)

    @property
    def man_name(self) -> str:
        return "gaia-" + "-".join(self.path)


COMMANDS: Dict[Tuple[str, ...], Command] = {}


def command(*path: str, summary: str, description: str, args: Sequence[Arg] = (),
            examples: Sequence[Tuple[str, str]] = (), see_also: Sequence[str] = (),
            rescue: bool = False, changes_state: bool = False):
    """Register the decorated function as `gaia <path>`."""
    def wrap(fn):
        if path in COMMANDS:
            raise ValueError(f"gaia {' '.join(path)} is registered twice")
        COMMANDS[path] = Command(tuple(path), summary, description.strip(), fn, list(args), list(examples),
                                 list(see_also), rescue, changes_state)
        return fn
    return wrap


def ordered() -> List[Command]:
    return [COMMANDS[p] for p in sorted(COMMANDS)]


def groups() -> Dict[str, List[Command]]:
    """Top-level word -> its commands ("rescue" -> rescue, rescue status...)."""
    out: Dict[str, List[Command]] = {}
    for c in ordered():
        out.setdefault(c.path[0], []).append(c)
    return out


def find(words: Sequence[str]) -> Optional[Command]:
    """The longest registered command the words start with."""
    for n in range(len(words), 0, -1):
        c = COMMANDS.get(tuple(words[:n]))
        if c:
            return c
    return None


# ── help topics: longer reading, also shipped as man pages ─────────────

@dataclass
class Topic:
    name: str
    summary: str
    text: str


TOPICS: Dict[str, Topic] = {}


def topic(name: str, summary: str, text: str) -> None:
    TOPICS[name] = Topic(name, summary, text.strip())
