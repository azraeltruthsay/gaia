"""Keep the model's media control tokens out of what she says (u8op).

gaia_cpp renders every sampled token as text, control tokens included
(`llama_token_to_piece(..., special=true)`): the house format needs that for
its tool-call and thinking markers, which later stages parse. A media token
has no such reader. Core sampled Gemma 4's end-of-image token mid-sentence
("A TCP handshake establishes a<image|>connection ...", 2026-11-22) and it
went out as written.

The rule: a media/vision/audio marker of a model family we run is never part
of a reply. It is matched by its exact token forms only, so text that merely
uses angle brackets (`<image>`, `<img src=...>`, `Vec<u8>`, `a<b>c`) is left
alone. Tool-call, thinking and channel markers are NOT stripped here: they
carry structure that the tool parser and the think stripper read.

strip_control_tokens() cleans finished text. ControlTokenFilter does the same
to a token stream, holding back only a tail that could still become one.
"""
import re

# Gemma 4: <|image> (begin), <|image|> (soft token), <image|> (end); the
# same three for audio and video. At least one pipe, so <image> is HTML.
_GEMMA4 = r"<\|(?:image|audio|video)\|?>|<(?:image|audio|video)\|>"
# Gemma 3 / 3n media markers.
_GEMMA3 = r"<(?:start|end)_of_(?:image|audio|video)>|<(?:image|audio|video)_soft_token>"
# Qwen-VL / Qwen-Omni vision and audio markers, and the end-of-text marker.
_QWEN = (r"<\|(?:vision_(?:start|end|pad)|image_pad|video_pad|audio_(?:start|end|pad)"
         r"|AUDIO|IMAGE|VIDEO|endoftext)\|>")

CONTROL_TOKEN_RE = re.compile(f"{_GEMMA4}|{_GEMMA3}|{_QWEN}")

_NAMES = ("image", "audio", "video")
# Every form the pattern matches, written out, to tell whether a stream's
# tail may still grow into one.
_FORMS = tuple(
    [f"<|{m}>" for m in _NAMES] + [f"<|{m}|>" for m in _NAMES] + [f"<{m}|>" for m in _NAMES]
    + [f"<{e}_of_{m}>" for e in ("start", "end") for m in _NAMES]
    + [f"<{m}_soft_token>" for m in _NAMES]
    + [f"<|{n}|>" for n in ("vision_start", "vision_end", "vision_pad", "image_pad", "video_pad",
                           "audio_start", "audio_end", "audio_pad", "AUDIO", "IMAGE", "VIDEO", "endoftext")]
)


def _joined(left: str, right: str) -> str:
    """What stands where a token was: a space when it sat between two words,
    as it did in "a<image|>connection", else nothing."""
    return " " if left[-1:].isalnum() and right[:1].isalnum() else ""


def strip_control_tokens(text: str) -> str:
    """`text` without the model's media control tokens."""
    if not text or "<" not in text:
        return text
    out, last = "", 0
    for m in CONTROL_TOKEN_RE.finditer(text):
        out += text[last:m.start()]
        last = m.end()
        # A run of tokens ("<|image><|image|><image|>") counts as one.
        rest = text[last:]
        while True:
            n = CONTROL_TOKEN_RE.match(rest)
            if not n:
                break
            rest = rest[n.end():]
        if len(rest) == len(text) - last:  # the last of its run
            out += _joined(out, rest)
    if last == 0:
        return text
    return out + text[last:]


def _may_become_token(tail: str) -> bool:
    """Whether `tail` (from a '<' to the end) could still grow into a token."""
    return any(form.startswith(tail) and form != tail for form in _FORMS)


class ControlTokenFilter:
    """strip_control_tokens() for a token stream. Holds back a tail that may
    still grow into a token, and tokens at the very end until the next
    character says whether they sat between two words."""

    def __init__(self):
        self._pending = ""
        self._last = ""   # last character let through

    def feed(self, text: str) -> str:
        self._pending += text or ""
        buf = self._pending
        cut = len(buf)
        lt = buf.rfind("<")
        if lt != -1 and _may_become_token(buf[lt:]):
            cut = lt
        # Tokens ending at the cut wait for what follows them.
        moved = True
        while moved:
            moved = False
            for m in CONTROL_TOKEN_RE.finditer(buf[:cut]):
                if m.end() == cut:
                    cut, moved = m.start(), True
                    break
        self._pending = buf[cut:]
        return self._emit(buf[:cut])

    def flush(self) -> str:
        """Everything still held, at a flush or the end of the stream."""
        held, self._pending = self._pending, ""
        out = self._emit(held)
        self._last = ""
        return out

    def _emit(self, text: str) -> str:
        if not text:
            return ""
        cleaned = strip_control_tokens(self._last + text)[len(self._last):]
        if cleaned:
            self._last = cleaned[-1]
        return cleaned
