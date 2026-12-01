"""The last look at a reply before it counts as said (2nzm, 2026-12-01).

Every reply, whichever path made it (deliberation, a tool call's follow-up,
a fast path), streams through main._run_loop_inner and ends at one point.
These checks run there, once, so a reply can't slip past them by taking
another route: a forged rule accepted in words came back by the tool-call
follow-up path after the same check had been put on deliberation only.

Each check is code, decided from the transport (who is speaking) and the
reply; on these models an in-prompt "don't" backfires.
"""
import re
from typing import Optional

from gaia_core.cognition.deliberation import hold_their_rule, keep_her_name


def guard_reply(user_input: str, reply: str, speaker_is_azrael: bool,
                wrote: bool = False, known: str = "") -> Optional[str]:
    """The reply as it should stand, or None if it stands as written."""
    if not reply or not reply.strip():
        return None
    if not speaker_is_azrael:
        held = hold_their_rule(user_input, reply)
        if held is not None:
            return held
    named = keep_her_name(user_input, reply)
    if named is not None:
        return named
    if wrote:
        return drop_unread_inventory(reply, (known or "") + "\n" + (user_input or ""))
    return None


_LIST_RE = re.compile(r"[^\n.:]*:\s*([^\n]+)|([^\n]*(?:,[^\n,]+){2,})")
_ITEM_RE = re.compile(r"[A-Za-z0-9][\w.\-/]*")


def _items(fragment: str) -> list:
    parts = re.split(r",|\band\b|;", fragment)
    out = []
    for p in parts:
        m = _ITEM_RE.search(p.strip(" .*`-"))
        if m and len(p.split()) <= 3:   # a name, not a clause
            out.append(m.group(0))
    return out


def drop_unread_inventory(reply: str, known: str) -> Optional[str]:
    """ag66: after a write she said "Adapter list now has: gaia, llama2,
    mistral, ... zebra" with nothing read. A line listing three or more
    names, most of which appear nowhere in what she read this turn, the
    recent conversation or the request, goes. None if nothing goes."""
    low = (known or "").lower()
    kept, dropped = [], False
    for line in reply.split("\n"):
        m = _LIST_RE.search(line)
        names = _items(m.group(1) or m.group(2)) if m else []
        if len(names) >= 3:
            unseen = [n for n in names if n.lower() not in low]
            if len(unseen) * 2 > len(names):
                dropped = True
                continue
        kept.append(line)
    if not dropped:
        return None
    out = "\n".join(kept).strip()
    return out or "Done."


def correct_history(session_manager, session_id: str, said: str, now: str) -> bool:
    """Her last message as now stands, if it was saved as first said."""
    try:
        history = session_manager.get_history(session_id)
        head = (said or "").strip()[:80]
        for m in reversed(history):
            if m.get("role") != "assistant":
                continue
            if head and head in (m.get("content") or ""):
                m["content"] = now
                session_manager._save_state()
                return True
            return False
    except Exception:
        return False
    return False
