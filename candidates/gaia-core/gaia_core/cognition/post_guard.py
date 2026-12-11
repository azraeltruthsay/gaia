"""A Discord post she wasn't asked for doesn't go out (quz8, 2026-12-11).

Told "No no, my recent post, not your previous idea", her tool selector read
"post" as something to do: it picked discord(post), wrote a message about a
draft nobody had sent, and posted it into the channel she was answering.
Two checks, by code, before a picked post runs:

- Not into the conversation she's answering: her reply goes there anyway.
- Only when someone asked for a post: "post it in the Grotto", "tell the
  group...", "let them know" -- not "my post", "that post", "the last post".
"""
from __future__ import annotations

import re

# A request to send something: a verb used as a verb. "post" after a
# possessive or article is a noun ("my recent post").
_VERB_RE = re.compile(
    r"\b(post|send|share|announce|message|ping|tell|let\s+\w+\s+know|say)\b", re.IGNORECASE)
_NOUN_BEFORE = frozenset(
    "my your his her their our its the a an this that these those recent last latest previous "
    "earlier new old first next same".split())
_TELL_SELF_RE = re.compile(r"^\s*(?:me|us)\b", re.IGNORECASE)


def asks_to_post(text: str) -> bool:
    """Someone asks her to post or pass something on."""
    for m in _VERB_RE.finditer(text or ""):
        before = re.findall(r"[A-Za-z']+", text[:m.start()])
        if before and before[-1].lower() in _NOUN_BEFORE:
            continue
        if m.group(1).lower() in ("tell", "say") and _TELL_SELF_RE.match(text[m.end():]):
            continue  # "tell me ..." is a question for her reply
        return True
    return False


def refuse_on_ambient(tool: str, params: dict, addressed: bool) -> str:
    """On a turn not addressed to her (she decided to chime in on a chat she
    overheard), she talks; she doesn't act. 2026-12-11: "To GAIA?" re-posted
    someone's message, and "Save scumming for victory!" became a file write
    of victory.txt (the approval gate stopped it). Read-only picks may run."""
    if addressed:
        return ""
    from gaia_core.cognition.tool_selector import is_read_only
    if is_read_only(tool, params or {}):
        return ""
    return "an action on a message that wasn't addressed to her"


def refuse_post(tool: str, params: dict, session_id: str, user_input: str, forced: bool = False) -> str:
    """Why a picked tool call shouldn't run ("" when it may)."""
    if tool != "discord" or str((params or {}).get("action", "")).lower() != "post":
        return ""
    try:
        from gaia_common.utils.discord_channels import channel_id
        target = f"discord_channel_{channel_id((params or {}).get('channel') or '')}"
    except ValueError:
        target = ""  # gaia-mcp refuses it with the reason
    if target and target == session_id:
        return "a post into the conversation she is answering; her reply goes there"
    if not forced and not asks_to_post(user_input):
        return "nobody asked her to post anything"
    return ""
