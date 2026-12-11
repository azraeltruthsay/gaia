""""Look at my post": when she can't see it, she says so (12i9, 2026-12-11).

Asked to "look at my post and flesh it out", with nothing of theirs in the
conversation (it had arrived while she was asleep), she reformatted her own
earlier idea instead. When a person points at something of theirs in this
conversation ("my post", "my message", "what I sent") and there is no
earlier message from them, in her history or her conversation record, she
answers by code: she can't see it, and asks them to paste it.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

_NOUNS = r"(post|message|msg|comment|idea|draft|write-?up|pitch|notes?)"
_REF_RE = re.compile(
    rf"\b(?:my\s+(?:(?:recent|last|latest|earlier|previous|new|other)\s+)?{_NOUNS}|"
    rf"what\s+I\s+(?:just\s+)?(?:posted|sent|wrote|shared)|the\s+{_NOUNS}\s+I\s+(?:just\s+)?(?:posted|sent|wrote|shared))\b",
    re.IGNORECASE)
_LINK_RE = re.compile(r"https?://|discord\.com/channels/", re.IGNORECASE)
_LABEL_RE = re.compile(r"^\s*([^:\n]{1,64}):\s")


def _body(text: str) -> str:
    return _LABEL_RE.sub("", text or "", count=1).strip()


def _by(text: str, speaker: str) -> bool:
    m = _LABEL_RE.match(text or "")
    return bool(m) and m.group(1).strip().lower() == speaker.lower()


def refers_to_own(text: str) -> Optional[str]:
    """The thing of theirs a message points at ("post"), else None."""
    body = _body(text)
    if _LINK_RE.search(body) or len(body) > 300:
        return None   # it's here, or this message is the thing itself
    m = _REF_RE.search(body)
    if not m:
        return None
    noun = next((g for g in m.groups() if g), None)
    return (noun or "message").lower().replace("msg", "message")


def has_earlier(speaker: str, current: str, history: Iterable[Dict], records: Iterable[Dict],
                channel: bool) -> bool:
    """Whether anything they said before this message is where she can see it."""
    cur = _body(current)
    for m in history:
        if m.get("role") != "user":
            continue
        text = m.get("content") or ""
        if _body(text) == cur:
            continue
        if not channel or _by(text, speaker):
            return True
    for r in records:
        text = r.get("user") or ""
        if _body(text) == cur:
            continue
        if not channel or _by(text, speaker):
            return True
    return False


def handle(user_input: str, session_id: str, history: List[Dict], speaker: str = "",
           records: Optional[List[Dict]] = None) -> Optional[str]:
    """Her reply when they point at something of theirs she can't see, else None."""
    noun = refers_to_own(user_input)
    if not noun:
        return None
    channel = session_id.startswith("discord_channel_")
    if channel and not speaker:
        return None   # can't tell whose it is: let her answer
    if records is None:
        try:
            from gaia_common.utils.conversation_memory import ConversationMemory
            records = ConversationMemory().latest(session_id, 60)
        except Exception:
            records = []
    if has_earlier(speaker, user_input, history[-40:], records, channel):
        return None
    return (f"I don't see a {noun} from you in this conversation, so I can't tell which one you mean. "
            f"Could you paste it here?")
