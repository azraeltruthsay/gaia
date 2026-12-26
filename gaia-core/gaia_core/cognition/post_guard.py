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


# A message that asks for something: a question, or a request to look
# something up. "Or reading every page, but deciding when you want to
# intervene" asks for nothing (n89x, 2026-12-11).
_SPEAKER_RE = re.compile(r"^([^:\n]{1,64}):\s")
_ASK_START_RE = re.compile(
    r"^\W*(?:(?:hey|ok|okay|so|um|well|also|and|but|gaia)\b[,\s]*)*"
    r"(?:can|could|would|will|does|do|did|is|are|was|were|has|have|what|what's|whats|who|who's|whom|whose|"
    r"where|where's|when|which|why|how|anyone|anybody|someone|somebody|search|look\s+up|find|check|"
    r"google|pull\s+up|show\s+me|tell\s+me|remind\s+me)\b", re.IGNORECASE)


def chat_asks(text: str) -> bool:
    """The message itself asks for something: a question, or a request to
    look something up. A remark in a conversation doesn't."""
    body = _SPEAKER_RE.sub("", text or "", count=1).strip()
    if not body:
        return False
    try:
        from gaia_core.cognition.ambient_interject import not_for_her
        if not_for_her(text):
            return False
    except Exception:
        pass
    return "?" in body or bool(_ASK_START_RE.match(body))


def refuse_on_ambient(tool: str, params: dict, addressed: bool, user_input: str = "") -> str:
    """On a turn not addressed to her (she decided to chime in on a chat she
    overheard), she talks; she doesn't act. 2026-12-11: "To GAIA?" re-posted
    someone's message, and "Save scumming for victory!" became a file write
    of victory.txt (the approval gate stopped it). A read-only pick (T1,
    not a write) may run only when the message itself asks for something;
    nothing above the read tier runs at all (496d, n89x)."""
    if addressed:
        return ""
    from gaia_core.cognition.tool_selector import is_read_only
    if not is_read_only(tool, params or {}):
        return "an action on a message that wasn't addressed to her"
    if not chat_asks(user_input):
        return "a lookup nobody asked for, on a message that wasn't addressed to her"
    return ""


# A story's facts don't go where the world's are kept (j80s).
_FACT_STORES = {"knowledge": {"add", "kg_add"}, "palace": {"store", "pin"}}


def refuse_story_fact(tool: str, params: dict, user_input: str, history=None) -> str:
    """A fact store on a turn of a story they're making up. "Let's make up a
    story. A keeper named Odile finds a brass key. Remember that." was kept
    "as a true fact about this world" (knowledge add) and filed under
    technical/infrastructure (palace store); a later question was answered
    from it. The conversation record keeps the story, and finds it."""
    action = str((params or {}).get("action", "")).lower()
    if action not in _FACT_STORES.get(tool, ()):
        return ""
    from gaia_core.cognition.this_conversation import in_a_story
    if not in_a_story(user_input, history):
        return ""
    return "a made-up story isn't a fact about the world; the conversation keeps it"


def unasked_lookup_turn(agent, session_id: str, user_input: str) -> bool:
    """Her tool selector judged this turn needs no tool, and the message
    doesn't ask for a lookup (sj4e)."""
    try:
        if not agent.selector_said_no_tool(session_id, user_input or ""):
            return False
        from gaia_core.cognition.nlu.intent_detection import asks_to_look_up, asks_to_research
        return not (asks_to_look_up(user_input or "") or asks_to_research(user_input or ""))
    except Exception:
        return False


def refuse_unasked_lookup(tool: str, params: dict, no_tool_turn: bool) -> str:
    """A lookup she wrote into her reply on a turn her own tool selector had
    judged needs none, when the message doesn't ask for one (sj4e; see
    unasked_lookup_turn). In a story they were making up, "What might be
    inside?" became knowledge(search 'contacts experts navigation'), and she
    then said the query didn't go through. Read-only picks only: the rest
    have their own gates."""
    if not no_tool_turn:
        return ""
    from gaia_core.cognition.tool_selector import is_read_only
    if not is_read_only(tool, params or {}):
        return ""
    return "a lookup her tool selector had judged this turn didn't need, and nobody asked for one"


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
