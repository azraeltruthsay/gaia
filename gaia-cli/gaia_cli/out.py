"""Printing: colour only on a terminal (and never with NO_COLOR), tables that
fit, times in the operator's timezone (logs are UTC; people read local)."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Iterable, List, Sequence

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - Python < 3.9
    ZoneInfo = None  # type: ignore

_CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34", "cyan": "36"}


def colour_on(stream=None) -> bool:
    stream = stream or sys.stdout
    return (not os.environ.get("NO_COLOR")) and hasattr(stream, "isatty") and stream.isatty()


def paint(text: str, *styles: str, on: bool = None) -> str:
    if on is None:
        on = colour_on()
    if not on or not styles:
        return text
    return "\033[" + ";".join(_CODES[s] for s in styles) + "m" + text + "\033[0m"


def mark(ok) -> str:
    """✓ / ✗ / · for good / bad / unknown."""
    if ok is None:
        return paint("·", "dim")
    return paint("✓", "green") if ok else paint("✗", "red")


def heading(text: str) -> str:
    return paint(text, "bold")


def table(rows: Sequence[Sequence[str]], indent: int = 2) -> str:
    if not rows:
        return ""
    widths = [max(len(_plain(r[i])) for r in rows if i < len(r)) for i in range(max(len(r) for r in rows))]
    lines = []
    for r in rows:
        cells = [str(c) + " " * (widths[i] - len(_plain(str(c)))) for i, c in enumerate(r)]
        lines.append(" " * indent + "  ".join(cells).rstrip())
    return "\n".join(lines)


def _plain(s: str) -> str:
    import re
    return re.sub(r"\033\[[0-9;]*m", "", str(s))


def local_tz():
    name = os.environ.get("GAIA_USER_TZ", "America/Los_Angeles")
    if ZoneInfo is None:
        return timezone.utc
    try:
        return ZoneInfo(name)
    except Exception:
        return timezone.utc


def local_time(stamp: str) -> str:
    """An ISO time (UTC or with an offset) as the operator's local time."""
    if not stamp:
        return ""
    try:
        t = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return str(stamp)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    t = t.astimezone(local_tz())
    return t.strftime("%Y-%m-%d %I:%M %p %Z")


def emit_json(data) -> None:
    json.dump(data, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")


def lines(items: Iterable[str]) -> List[str]:
    return [str(i) for i in items]
