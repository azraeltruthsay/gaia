"""What's on a project's record about what was just said (2fmh).

Her prompt in a project channel shows the decisions, the newest open
questions and the most raised ideas; a long brainstorm has many more. Each
turn, the items not shown that relate to the message are added: an idea
from yesterday comes back when someone talks about it again, without her
having to think to look.

Related = embedding similarity (the session indexer's model) plus a bonus
for each content word they share: the embedder alone scored "Did we decide
on an engine?" against "Godot 4 is the engine" 0.26 and "Oh so like tier 7
is humans?" against "Tiers based on mastering different supply chains"
0.38, while small talk ("lol nice") stayed under 0.16.
"""
from __future__ import annotations

import logging
import re
from typing import Callable, List, Optional

logger = logging.getLogger("GAIA.ProjectLookup")

FLOOR = 0.4
MAX_ITEMS = 6
WORD_BONUS = 0.15
_STOP = {"what", "that", "this", "with", "have", "about", "think", "there", "their", "they", "would",
         "could", "should", "like", "just", "some", "from", "were", "been", "also", "more", "into",
         "then", "than", "them", "your", "yours", "ours", "will", "does", "doing", "game", "maybe",
         "really", "kind", "sort", "thing", "things", "make", "made", "want", "need", "gaia"}
_cache: dict = {}


def _words(text: str) -> set:
    out = set()
    for w in re.findall(r"[a-z][a-z']+", (text or "").lower()):
        w = w.strip("'")
        if w.endswith("s") and len(w) > 4:
            w = w[:-1]
        if len(w) >= 4 and w not in _STOP:
            out.add(w)
    return out


def _encoder() -> Optional[Callable[[List[str]], object]]:
    try:
        from gaia_core.memory.session_history_indexer import _get_embed_model
        model = _get_embed_model()
    except Exception:  # noqa: BLE001 - words only
        return None
    if model is None:
        return None
    return lambda texts: model.encode(texts, show_progress_bar=False)


def related(text: str, rest: List[dict], encode=None, floor: float = FLOOR,
            k: int = MAX_ITEMS) -> List[dict]:
    """The items in rest most related to text, best first (at most k)."""
    import numpy as np
    text = (text or "").strip()
    rest = [i for i in rest if i.get("text")]
    if not text or not rest:
        return []
    said = _words(text)
    bonus = np.array([WORD_BONUS * min(2, len(said & _words(i["text"]))) for i in rest], dtype=np.float32)
    sims = np.zeros(len(rest), dtype=np.float32)
    encode = encode if encode is not None else _encoder()
    if encode is not None:
        texts = [i["text"] for i in rest]
        missing = [t for t in texts if t not in _cache]
        vecs = np.asarray(encode([text] + missing), dtype=np.float32)
        vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        if len(_cache) + len(missing) > 5000:
            _cache.clear()
            missing, vecs = texts, np.asarray(encode([text] + texts), dtype=np.float32)
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        for t, v in zip(missing, vecs[1:]):
            _cache[t] = v
        sims = np.stack([_cache[t] for t in texts]) @ vecs[0]
    score = sims + bonus
    order = [int(j) for j in np.argsort(-score) if score[j] >= floor]
    return [rest[j] for j in order[:k]]
