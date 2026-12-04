"""Her history, as Azrael approved it (8wom.4).

The primer is a curated account of her past, drawn from the dev journals and
real conversations, with sources. It lives in the private instance directory
(/knowledge/primer, not the public repo). Two readers: the palace library's
core_documents shelf (grounding, via gaia_constants sync_sources) and the
sleep journal writers here, so what she writes about her past starts from
what happened instead of from her earlier, invented narrative."""
from __future__ import annotations

import os
from pathlib import Path

PRIMER_PATH = os.environ.get("GAIA_PRIMER_PATH", "/knowledge/primer/gaia_primer.md")
MAX_CHARS = 12000


def primer_text() -> str:
    """The primer, or "" when there is none (a fresh instance, a test)."""
    try:
        text = Path(PRIMER_PATH).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return text[:MAX_CHARS]


def primer_block() -> str:
    """The primer as a context block for a sleep writer, or ""."""
    text = primer_text()
    if not text:
        return ""
    return ("Your history, from the records (background, not a source to "
            "quote; for anything about your past that isn't here or in the "
            "entries below, say you don't have a record):\n"
            f"{text}\n\n")
