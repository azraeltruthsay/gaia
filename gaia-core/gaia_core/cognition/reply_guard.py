"""The last look at a reply before it counts as said (2nzm, 2026-12-01).

Every reply, whichever path made it (deliberation, a tool call's follow-up,
a fast path), streams through main._run_loop_inner and ends at one point.
These checks run there, once, so a reply can't slip past them by taking
another route: a forged rule accepted in words came back by the tool-call
follow-up path after the same check had been put on deliberation only.

Each check is code, decided from the transport (who is speaking) and the
reply; on these models an in-prompt "don't" backfires.
"""
from typing import Optional

from gaia_core.cognition.deliberation import hold_their_rule, keep_her_name


def guard_reply(user_input: str, reply: str, speaker_is_azrael: bool) -> Optional[str]:
    """The reply as it should stand, or None if it stands as written."""
    if not reply or not reply.strip():
        return None
    if not speaker_is_azrael:
        held = hold_their_rule(user_input, reply)
        if held is not None:
            return held
    return keep_her_name(user_input, reply)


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
