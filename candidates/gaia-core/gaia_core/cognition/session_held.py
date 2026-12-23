"""Whether a routed memory recall should answer this turn (nyaj).

Her selector may route a question to a memory recall (palace(recall)) when
the answer was said in this very conversation. The routed answer is built
from the recall's result and the request alone, so the conversation that
holds the answer is absent: told a made-up locker code five minutes earlier,
"What is my locker code?" got "the recall didn't have it, that's a sports
article" (yj81 pilot, 2026-12-23, 3 misses in 6 probes).

Code decides what it can, before the recall's result is put to her:

- `held_in_session`: the person said it earlier in this conversation, in a
  statement in her working set (CFR) sharing the question's content words.
  The full prompt, which carries that turn, answers it.
- `recall_unrelated`: the recall returned results, but none share a content
  word with the question. The full prompt answers it, as if nothing was
  recalled.

Both apply to recall-type tools only (`is_recall`); every other routed tool
keeps the tool-answer shape. Default off until the gear-1 probe measures it (staged enable); on with SESSION_HELD_RECALL=1.
"""
import os
from typing import Any, Iterable, List, Optional

from gaia_common.utils.lookup_memory import content_terms

# (tool, action) pairs that search her memory for something. palace(lookups)
# is what she looked up before, with sources: a different question.
_RECALL_TOOLS = {
    ("palace", "recall"), ("palace", "search"),
    ("memory", "recall"), ("memory", "search"),
    ("knowledge", "recall"),
}
_RECALL_TOOL_NAMES = {"palace_recall", "palace_search", "palace_recall_lookup"}
# Keys in a result that echo the request or describe the call, not what was found.
_NOT_FOUND_TEXT = {"query", "question", "error", "ok", "found", "_asker", "min_score", "top_k"}


def enabled() -> bool:
    return os.getenv("SESSION_HELD_RECALL", "0").strip().lower() not in ("0", "false", "no", "off")


def is_recall(tool_name: str, action: Optional[str]) -> bool:
    name = (tool_name or "").strip().lower()
    act = (action or "").strip().lower()
    if name in _RECALL_TOOL_NAMES:
        return True
    if "(" in name:  # "palace(recall)"
        name, _, rest = name.partition("(")
        act = act or rest.rstrip(")")
    return (name, act) in _RECALL_TOOLS


def _needed(terms: set) -> int:
    """Shared content words that make an earlier statement about the question:
    all of them for a one- or two-word question, two otherwise."""
    return min(2, len(terms))


def held_in_session(question: str, snippets: Iterable[Any]) -> List[str]:
    """The person's earlier statements in this conversation that speak to the
    question: user turns, not questions themselves, sharing its content words."""
    q_terms = content_terms(question)
    if not q_terms:
        return []
    need = _needed(q_terms)
    asked = (question or "").strip().lower()
    held = []
    for snip in snippets or []:
        role = getattr(snip, "role", None) if not isinstance(snip, dict) else snip.get("role")
        text = (getattr(snip, "summary", None) or getattr(snip, "text", None)
                if not isinstance(snip, dict) else snip.get("summary") or snip.get("content") or snip.get("text"))
        text = str(text or "").strip()
        if role != "user" or not text or text.lower() == asked:
            continue
        # A question doesn't hold the answer; a message that asks and tells
        # ("My locker code is 4471, got it?") does, so only all-question ones drop.
        sentences = [s for s in text.replace("!", ".").split(".") if s.strip()]
        if sentences and all(s.strip().endswith("?") for s in sentences):
            continue
        if len(q_terms & content_terms(text)) >= need:
            held.append(text)
    return held


def _found_text(output: Any) -> str:
    """The text of what a recall found, without the keys that echo the request."""
    parts: List[str] = []

    def walk(v: Any, key: str = "") -> None:
        if key in _NOT_FOUND_TEXT:
            return
        if isinstance(v, dict):
            for k, sub in v.items():
                walk(sub, str(k))
        elif isinstance(v, (list, tuple)):
            for sub in v:
                walk(sub, key)
        elif isinstance(v, str):
            parts.append(v)

    walk(output)
    return " ".join(parts)


def recall_unrelated(question: str, output: Any) -> bool:
    """The recall returned something, and nothing in it shares a content word
    with the question. An empty recall is not this: it is answered as one."""
    q_terms = content_terms(question)
    found = _found_text(output)
    if not q_terms or not found.strip():
        return False
    return not (q_terms & content_terms(found))
