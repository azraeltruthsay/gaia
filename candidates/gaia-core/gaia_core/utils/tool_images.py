"""She sees what a tool returns (tl1p.4).

A tool result that carries a picture (sketch draw/show: ``{"image": "/shared/sketches/<id>.png"}``)
puts that picture in front of her on the turn that answers the call, as an image part in the
same form an incoming attachment takes (``image_part``, used by prompt_builder for attachments too).

Bounded on purpose:
- files only under an allowed root (``GAIA_TOOL_IMAGE_ROOTS``, colon-separated, default
  ``/shared/sketches``), resolved with realpath so ``..`` and symlinks can't step out;
- png / jpg / webp only, by extension AND by the file's first bytes;
- a size cap (``GAIA_TOOL_IMAGE_MAX_BYTES``, default 4 MB);
- base64 only from a field that says it is an image (``image_base64`` / ``image_b64``, or a
  ``data:image/...;base64,`` URI in an image field);
- one image a turn, from the result itself or one wrapper level (``result``/``output``/...),
  never from lists: a listing of sketches is not a look at one.

When the model answering can't take images, the picture is named in a text note instead.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import time
from typing import Any, List, Optional

logger = logging.getLogger("GAIA.ToolImages")

DEFAULT_ROOTS = "/shared/sketches"
DEFAULT_MAX_BYTES = 4 * 1024 * 1024
MAX_IMAGES = 1

_EXT_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
_PATH_KEYS = ("image", "image_path", "path", "file", "png")
_B64_KEYS = ("image_base64", "image_b64")
_WRAPPER_KEYS = ("result", "output", "data", "content", "response")
# Model names that take no images (cloud fallback); the local tiers both load a projector.
_TEXT_ONLY_HINTS = ("groq", "oracle", "openai", "gpt")


def image_part(location: str) -> dict:
    """One image content part, the shape the engine reads (a /path or a data: URI)."""
    return {"type": "image_url", "image_url": {"url": location}}


def _roots() -> List[str]:
    raw = os.environ.get("GAIA_TOOL_IMAGE_ROOTS", DEFAULT_ROOTS)
    return [os.path.realpath(r) for r in raw.split(":") if r.strip()]


def _max_bytes() -> int:
    try:
        return int(os.environ.get("GAIA_TOOL_IMAGE_MAX_BYTES", DEFAULT_MAX_BYTES))
    except ValueError:
        return DEFAULT_MAX_BYTES


def _sniff(head: bytes) -> Optional[str]:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def safe_image_path(path: Any) -> Optional[str]:
    """The resolved path if it is an allowed image file, else None."""
    if not isinstance(path, str) or not path or "\x00" in path or len(path) > 1024:
        return None
    if path.startswith("file://"):
        path = path[len("file://"):]
    if not os.path.isabs(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext not in _EXT_MIME:
        return None
    real = os.path.realpath(path)
    if not any(os.path.commonpath([real, root]) == root for root in _roots()):
        return None
    try:
        if not os.path.isfile(real):
            return None
        size = os.path.getsize(real)
        if size <= 0 or size > _max_bytes():
            return None
        with open(real, "rb") as f:
            mime = _sniff(f.read(16))
    except OSError:
        return None
    if mime is None or mime != _EXT_MIME[ext]:
        return None
    return real


def _safe_b64(value: Any) -> Optional[str]:
    """A data: URI for an explicitly-image base64 value, else None."""
    if not isinstance(value, str) or not value:
        return None
    data = value
    if value.startswith("data:"):
        head, _, data = value.partition(",")
        if not head.startswith("data:image/") or ";base64" not in head:
            return None
    if len(data) > _max_bytes() * 4 // 3 + 4:
        return None
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return None
    mime = _sniff(raw[:16])
    if not raw or len(raw) > _max_bytes() or mime is None:
        return None
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _from_dict(d: dict) -> List[str]:
    found: List[str] = []
    for k in _PATH_KEYS:
        v = d.get(k)
        if isinstance(v, str):
            if v.startswith("data:image/"):
                uri = _safe_b64(v)
                if uri:
                    found.append(uri)
                continue
            p = safe_image_path(v)
            if p:
                found.append(p)
    for k in _B64_KEYS:
        uri = _safe_b64(d.get(k))
        if uri:
            found.append(uri)
    return found


def find_tool_images(result: Any, limit: int = MAX_IMAGES) -> List[str]:
    """Image locations (a safe file path or a data: URI) a tool result carries, at most `limit`."""
    if isinstance(result, str) and result.lstrip().startswith("{"):
        try:
            result = json.loads(result)
        except ValueError:
            return []
    if not isinstance(result, dict):
        return []
    if result.get("ok") is False:
        return []
    found = _from_dict(result)
    for wk in _WRAPPER_KEYS:
        inner = result.get(wk)
        if isinstance(inner, str) and inner.lstrip().startswith("{"):
            try:
                inner = json.loads(inner)
            except ValueError:
                inner = None
        if isinstance(inner, dict) and inner.get("ok") is not False:
            found.extend(_from_dict(inner))
    out: List[str] = []
    for loc in found:
        if loc not in out:
            out.append(loc)
    return out[:max(0, limit)]


def model_takes_images(model_name: Optional[str]) -> bool:
    """Whether the model answering can look. Unnamed means a local tier (Core and Prime
    both load a projector); the cloud fallback is text only. GAIA_TOOL_IMAGES=0 turns it off."""
    if os.environ.get("GAIA_TOOL_IMAGES", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    name = (model_name or "").lower()
    return not any(h in name for h in _TEXT_ONLY_HINTS)


def _note(locations: List[str]) -> str:
    where = ", ".join(loc if not loc.startswith("data:") else "an inline image" for loc in locations)
    return f"\n\n(It also made a picture, {where}. You can't see it on this turn.)"


# idr0.1.1: the picture was in front of her only on the turn that answered
# the tool; asked "is it how you wanted it to look?" next, she didn't see it
# and invented ("the bird needs a neck"). The last picture she saw in each
# conversation, so a later message about it shows it to her again.
_SEEN: "dict[str, tuple[str, float, int, str]]" = {}   # session -> (location, when, turns since, last message)
_SEEN_MAX = 256
SEEN_TTL_S = 30 * 60
_ABOUT_PICTURE_RE = re.compile(
    r"\b(picture|pictures|drawing|drawings|sketch\w*|image|painting|paint\w*|draw\w*|drew|colou?rs?"
    r"|look(?:s|ed)?\s+like|look\s+at\s+it|wanted\s+it\s+to\s+look|how\s+it\s+looks)\b", re.IGNORECASE)
_POINTING_RE = re.compile(r"\b(it|that|this)\b", re.IGNORECASE)
EARLIER_LABEL = "(Your picture from earlier in this conversation.)"


def remember_seen(session_id: Optional[str], location: str) -> None:
    if not session_id or not location:
        return
    if len(_SEEN) >= _SEEN_MAX and session_id not in _SEEN:
        _SEEN.pop(min(_SEEN, key=lambda k: _SEEN[k][1]))
    _SEEN[session_id] = (location, time.time(), 0, "")


def seen_picture(session_id: Optional[str]) -> Optional[str]:
    """The picture she last saw in this conversation (within the TTL), or None."""
    got = _SEEN.get(session_id or "")
    if not got or time.time() - got[1] > SEEN_TTL_S:
        return None
    return got[0]


def picture_for_followup(session_id: Optional[str], text: str) -> Optional[str]:
    """The picture she saw earlier in this conversation, if this message is
    about it: picture words, or "it"/"that" on the very next turn. A prompt
    can be built more than once a turn: a turn counts when the message changes."""
    got = _SEEN.get(session_id or "")
    if not got:
        return None
    location, when, turns, last = got
    text = text or ""
    if text != last:
        turns = turns + 1 if last else 0
        _SEEN[session_id] = (location, when, turns, text)
    if time.time() - when > SEEN_TTL_S:
        _SEEN.pop(session_id, None)
        return None
    if location.startswith("data:"):
        safe = location
    else:
        safe = safe_image_path(location)
        if safe is None:
            return None
    about = bool(_ABOUT_PICTURE_RE.search(text)) or (turns == 0 and bool(_POINTING_RE.search(text)))
    return safe if about else None


def attach_tool_images(messages: list, result: Any, model_name: Optional[str] = None,
                       session_id: Optional[str] = None) -> list:
    """`messages` with the tool result's picture added to the last user turn.

    Vision model: the user turn becomes [text, image part]. Otherwise a short text note
    names the picture. No picture (or anything fails): `messages` unchanged."""
    try:
        locations = find_tool_images(result)
        if not locations or not messages:
            return messages
        idx = next((i for i in range(len(messages) - 1, -1, -1)
                    if isinstance(messages[i], dict) and messages[i].get("role") == "user"), None)
        if idx is None:
            return messages
        turn = dict(messages[idx])
        content = turn.get("content")
        if isinstance(content, list):
            parts = list(content)
        else:
            parts = [{"type": "text", "text": content or ""}]
        if model_takes_images(model_name):
            parts += [image_part(loc) for loc in locations]
            turn["content"] = parts
            remember_seen(session_id, locations[-1])
            logger.info("Tool result picture attached to her next look (%d image)", len(locations))
        else:
            if isinstance(content, list):
                parts.append({"type": "text", "text": _note(locations).strip()})
                turn["content"] = parts
            else:
                turn["content"] = (content or "") + _note(locations)
            logger.info("Tool result picture named in text (model %r takes no images)", model_name)
        out = list(messages)
        out[idx] = turn
        return out
    except Exception:
        logger.debug("attach_tool_images failed (non-fatal)", exc_info=True)
        return messages


# What Core's image reader (mtmd's stb_image) opens as it is.
_READABLE_HEADS = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")


def viewable(location: str) -> Optional[str]:
    """`location` (a /path or a data: URI) as something Core can look at: as
    it is for PNG, JPEG, GIF or BMP; other pictures Pillow opens (WebP, TIFF)
    as a PNG data URI; None for anything else. An SVG palette sent as an
    image failed Core's whole call, and the reply came from the cloud
    fallback, which never saw it (2027-01-02)."""
    try:
        if location.startswith("data:"):
            head, _, data = location.partition(",")
            if ";base64" not in head:
                return None
            raw = base64.b64decode(data)
        elif location.startswith("/") and os.path.isfile(location):
            with open(location, "rb") as f:
                raw = f.read()
        else:
            return None
    except (OSError, ValueError, binascii.Error):
        return None
    if raw.startswith(_READABLE_HEADS):
        return location
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            out = io.BytesIO()
            im.convert("RGBA" if "A" in im.getbands() else "RGB").save(out, format="PNG")
        return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")
    except Exception:
        logger.info("Attachment at %s is not a picture she can look at", location[:60])
        return None


def unviewable_note(names: List[str]) -> str:
    """The fact about attachments that couldn't be shown to her."""
    return ("(Attached, in a format that can't be shown to you as a picture: " + ", ".join(names) + ".)")


def picture_pages(tool: str, action: str, result: Any) -> List[dict]:
    """A drawing she made (sketch(draw)) as page records, so gaia-web attaches
    it to her reply: a sketch only ever went to her own eyes, and Discord got
    "Here is the punk rocktopus" with no picture (2027-01-02). Files only,
    inside the allowed roots."""
    if (tool or "") != "sketch" or (action or "") != "draw":
        return []
    out = []
    for loc in find_tool_images(result):
        if loc.startswith("data:"):
            continue
        name = os.path.basename(loc)
        out.append({"id": os.path.splitext(name)[0], "title": "sketch", "filename": name, "path": loc})
    return out
