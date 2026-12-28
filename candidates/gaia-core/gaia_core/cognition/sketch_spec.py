"""She writes the spec for a picture she was asked to draw (tl1p.2).

Her tool selector names the sketch tool with a description ("a heron at
dusk") but never a spec: the selector sees only ``spec: object``, so the draw
was refused (2026-12-28). Here the mind on the GPU writes the spec in her
visual language, told the vocabulary and that it is abstract (fields and
particles, not objects), so what she later sees is what she composed, and
what she says about it can be checked against it.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Callable, List, Optional

logger = logging.getLogger("GAIA.SketchSpec")

_DESCRIPTION_KEYS = ("description", "prompt", "subject", "scene", "idea", "request", "text")
_JSON = re.compile(r"\{.*\}", re.S)


def wants_spec(params: dict) -> bool:
    """A draw with no spec of hers yet."""
    p = params or {}
    return p.get("action") == "draw" and not isinstance(p.get("spec"), (dict, str))


def description_of(params: dict, user_input: str = "") -> str:
    p = params or {}
    for k in _DESCRIPTION_KEYS:
        if isinstance(p.get(k), str) and p[k].strip():
            return p[k].strip()[:500]
    return (user_input or "").strip()[:500]


def prompt(description: str) -> List[dict]:
    from gaia_common.utils import visual_language as vl
    example = vl.__doc__.split("\n\n")[2].strip()
    return [{"role": "user", "content": (
        "You're making a picture in your own visual language. It is abstract: a vector field "
        f"({', '.join(vl.FIELD_TYPES)}), particles that trace it (start: {', '.join(vl.STARTS)}; "
        f"color_by: {', '.join(vl.COLOR_BY)}), a palette of hex colours, a still core, symmetry, "
        "glow and stars. It can't draw objects; it can carry a mood, a motion, a light.\n\n"
        f"An example spec:\n{example}\n\n"
        f"What to make: {description}\n\n"
        "Write the spec for it as you'd choose it: one JSON object and nothing else.")}]


def compose(description: str, generate: Callable[[List[dict]], str]) -> Optional[dict]:
    """Her spec for the description, or None if she gave no readable object."""
    try:
        raw = generate(prompt(description)) or ""
    except Exception:
        logger.debug("sketch spec: generation failed", exc_info=True)
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        spec = json.loads(m.group(0))
    except ValueError:
        return None
    return spec if isinstance(spec, dict) else None


def fill(params: dict, user_input: str, generate) -> dict:
    """The draw's params with her spec in them (and the description as the
    title if none); unchanged if she wrote none, so the tool says why."""
    if not wants_spec(params) or generate is None:
        return params
    desc = description_of(params, user_input)
    spec = compose(desc, generate)
    if spec is None:
        logger.info("sketch spec: none written for %r", desc[:80])
        return params
    logger.info("sketch spec: written for %r (%d keys)", desc[:80], len(spec))
    out = {k: v for k, v in params.items() if k not in _DESCRIPTION_KEYS}
    out["spec"] = spec
    out.setdefault("title", desc[:120])
    return out
