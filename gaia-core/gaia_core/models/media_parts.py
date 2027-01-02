"""Media parts of a chat request: which a message carries, and the message
without them (ip0f).

A model that can't take a part (the cloud fallback takes none; Core can't
open every file) gets, in its place, the fact that one was attached and
isn't shown. Groq used to get str() of the whole content list: the Python
repr, base64 recordings included, and a picture turn it never saw was
answered as if it had ("I've got the exact hex codes", 2027-01-02).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

_IMAGE_TYPES = ("image_url", "image")
_AUDIO_TYPES = ("audio_url", "input_audio", "audio")

IMAGE_NOTE = "(An image was attached here; it isn't shown to you.)"
AUDIO_NOTE = "(An audio clip was attached here; it isn't played to you.)"

# Errors that come from the media, not from the model being unavailable.
_MEDIA_ERROR_RE = re.compile(
    r"not a supported image|unsupported media|media \d+:|cannot identify image|"
    r"image could not be|failed to (?:load|decode) (?:image|audio)|data URI is not base64", re.I)


def _kind(part: Any) -> str:
    if not isinstance(part, dict):
        return ""
    t = part.get("type", "")
    if t in _IMAGE_TYPES:
        return "image"
    if t in _AUDIO_TYPES:
        return "audio"
    return ""


def has_media(messages: List[Dict[str, Any]]) -> bool:
    return any(isinstance(m, dict) and isinstance(m.get("content"), list)
               and any(_kind(p) for p in m["content"]) for m in messages or [])


def text_of(content: Any) -> str:
    """A message's content as text: its text parts, and a note for each
    image or audio part."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    out: List[str] = []
    for p in content:
        k = _kind(p)
        if k == "image":
            out.append(IMAGE_NOTE)
        elif k == "audio":
            out.append(AUDIO_NOTE)
        elif isinstance(p, dict) and p.get("type") == "text":
            out.append(str(p.get("text") or ""))
        elif isinstance(p, str):
            out.append(p)
    return "\n".join(x for x in out if x)


def without_media(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """The messages with every media part replaced by its note, and how many
    were replaced."""
    n = 0
    out = []
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(_kind(p) for p in c):
            n += sum(1 for p in c if _kind(p))
            m = dict(m, content=text_of(c))
        out.append(m)
    return out, n


def media_error(exc: BaseException) -> bool:
    """Whether a failed call failed on its media (a retry without it can answer)."""
    return bool(_MEDIA_ERROR_RE.search(str(exc) or ""))
