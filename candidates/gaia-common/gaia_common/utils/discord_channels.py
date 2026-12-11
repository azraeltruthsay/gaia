"""The Discord channels she may post to, by name (moved here from gaia-mcp's
discord_tools so gaia-core can tell where a post would land, quz8).

GAIA_DISCORD_CHANNELS: "name:id" pairs separated by commas (default: the
Grotto).
"""
from __future__ import annotations

import os
import re
from typing import Dict

DEFAULT_CHANNELS = "grotto:1484003096337191067"


def channels() -> Dict[str, str]:
    """{name: channel id} she may post to."""
    out = {}
    for pair in os.environ.get("GAIA_DISCORD_CHANNELS", DEFAULT_CHANNELS).split(","):
        name, _, cid = pair.strip().partition(":")
        if name and cid.strip().isdigit():
            out[name.strip().lower()] = cid.strip()
    return out


def channel_id(name: str) -> str:
    """The id of the channel a name means; the default channel for no name.
    ValueError when it isn't one she can post to."""
    allowed = channels()
    # "the-grotto", "#grotto", "GAIA's Grotto", "the Grotto channel": she named
    # it "the-grotto" and was refused (2026-11-12).
    raw = (name or "").strip().lower()
    if raw in allowed.values():
        return raw
    words = [w for w in re.split(r"[^a-z0-9]+", raw)
             if w and w not in ("the", "gaia", "gaias", "s", "channel", "discord", "my", "your", "her")]
    key = "".join(words) or next(iter(allowed), "")
    if key in allowed:
        return allowed[key]
    raise ValueError(f"not a channel she can post to: {name!r} (allowed: {', '.join(allowed) or 'none'})")
