"""Listening closely: her hearing, used on purpose (idr0.7.3 / 7gl4).

Every audio clip already gets a line from her hearing sense: what it sounds
like (gaia-audio /hear, CLAP). Listening closely is the second step, one she
takes when there's something to check: how well particular words fit the
clip ("a door closing", "rain"), scored by the same audio-text model among
AudioSet's 527 names plus hers.

The words are hers or the person's. A question that names a sound ("is that a
dog?", "do you hear rain?", "listen closely for a bell") brings its own. A
question about the clip that names none ("what's that noise?") is put to
her, in her inner voice, with what her hearing named: she says what she wants
to listen for, or NOTHING. Code runs the listening and hands her the result
as facts, beside what her hearing already said.

LISTEN_CLOSELY=0 turns it off.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Callable, List, Optional

logger = logging.getLogger("GAIA.ListenClosely")

MAX_WORDS = 4

# The person names a sound: "is that a dog", "do you hear rain", "sounds like a bell".
_NAMED_RE = re.compile(
    r"\b(?:is\s+(?:that|this|it|there)|are\s+(?:those|these|there)|do\s+(?:you|i)\s+hear|can\s+you\s+hear|"
    r"did\s+you\s+hear|does\s+(?:that|this|it)\s+sound\s+like|(?:it\s+)?sounds?\s+like|"
    r"listen(?:ing)?\s+(?:closely\s+|carefully\s+)?for|hear\s+(?:a|an|any|the|some))\s+"
    r"(?:an?\s+|the\s+|some\s+|any\s+)?([^?.!;:\n]{2,80})", re.I)
# A question about the clip that names nothing to check.
_ABOUT_SOUND_RE = re.compile(
    r"\b(?:hear|heard|hearing|listen|sound|sounds|noise|noises|audio|clip|recording)\b", re.I)
_EXPLICIT_RE = re.compile(r"\blisten\s+(?:closely|carefully|again|harder)\b", re.I)
_TRAILING_RE = re.compile(r"\s+(?:in|on|at|from|there|here|right|now|too|again|or\s+not|maybe|to\s+(?:you|me))\b.*$", re.I)
_ARTICLE_RE = re.compile(r"^(?:an?|the|some|any)\s+", re.I)
_SPLIT_RE = re.compile(r"\s*(?:,|\bor\b|\band\b|/)\s*", re.I)
_STOP = frozenset({"it", "that", "this", "something", "anything", "nothing", "what", "me", "you", "them"})


def enabled() -> bool:
    return os.environ.get("LISTEN_CLOSELY", "1").strip().lower() not in ("0", "false", "no", "off")


_PERSON = frozenset({"i", "you", "me", "my", "your", "we", "am", "are", "is", "was", "were", "im", "i'm"})


def _clean(w: str) -> str:
    """One sound phrase, or "" for filler: a pronoun, a clause about the
    speaker ("am I imagining it"), anything over four words."""
    w = _ARTICLE_RE.sub("", _TRAILING_RE.sub("", w.strip()).strip(" '\""))
    toks = w.lower().split()
    if not toks or w.lower() in _STOP or len(toks) > 4 or any(t in _PERSON for t in toks) or len(w) > 48:
        return ""
    return w


def words_named(user_input: str) -> List[str]:
    """The sounds the message itself names, in order, at most MAX_WORDS."""
    out: List[str] = []
    for m in _NAMED_RE.finditer(user_input or ""):
        for part in _SPLIT_RE.split(m.group(1)):
            w = _clean(part)
            if w and w.lower() not in (x.lower() for x in out):
                out.append(w)
    return out[:MAX_WORDS]


def asks_about_sound(user_input: str) -> bool:
    return bool(_ABOUT_SOUND_RE.search(user_input or "") or _EXPLICIT_RE.search(user_input or ""))


def her_words(hud_lines: List[str], user_input: str, generate: Callable[[List[dict]], str],
              session_id: str = "") -> List[str]:
    """What she wants to listen for, in her own words, or []."""
    from gaia_core.cognition.inner_monologue import ask_myself
    heard = "\n".join(h for h in hud_lines if h) or "(my hearing named nothing)"
    thought = (f"Someone sent me a sound and said: \"{(user_input or '')[:300]}\"\n\n"
               f"My hearing says:\n{heard}\n\n"
               "I can listen closely for particular sounds and hear how well each fits the clip. "
               "Is there a sound I want to check before I answer?")
    answer = ask_myself(thought, generate, about="listen closely", session_id=session_id,
                        label="LISTEN FOR", form="the sounds to listen for, separated by commas",
                        my_form="the sounds I'll listen for, separated by commas")["say"] or ""
    out: List[str] = []
    for part in _SPLIT_RE.split(answer):
        w = _clean(part)
        if w and w.lower() not in (x.lower() for x in out):
            out.append(w)
    return out[:MAX_WORDS]


def fact_line(asked: List[dict]) -> str:
    """Her hearing's result, as facts (no instruction)."""
    from gaia_core.utils.hearing_hud import ordinal
    parts = [f"{a['words']} ({a['score']:.2f}, the best fit of all {a['of']} sounds)" if int(a["rank"]) == 1
             else f"{a['words']} ({a['score']:.2f}, {ordinal(int(a['rank']))} best fit of {a['of']} sounds)"
             for a in asked]
    return "Your hearing listened closely for: " + "; ".join(parts) + "."


def listen(payloads, words: List[str]) -> List[str]:
    """One fact line per clip that could be heard."""
    from gaia_core.utils.hearing_hud import hear
    lines = []
    for ap in payloads or []:
        get = (ap.get if isinstance(ap, dict) else lambda k, d=None: getattr(ap, k, d))
        res = hear(get("data_base64", "") or "", get("sample_rate", None), labels=False, ask=words)
        asked = (res or {}).get("asked") or []
        if asked:
            lines.append(fact_line(asked))
    return lines


def run(packet, user_input: str, session_id: str = "",
        generate: Optional[Callable[[List[dict]], str]] = None) -> Optional[str]:
    """Listen closely when the turn calls for it; the fact text put in the
    packet as a tool result, or None."""
    if not enabled():
        return None
    content = getattr(packet, "content", None)
    payloads = list(getattr(content, "audio_payloads", None) or [])
    if not payloads:
        return None
    words = words_named(user_input)
    how = "named in the message"
    if not words:
        if not asks_about_sound(user_input) or generate is None:
            return None
        huds = []
        for df in (getattr(content, "data_fields", None) or []):
            if getattr(df, "key", "") == "audio_hud" and isinstance(getattr(df, "value", None), list):
                huds = df.value
        words = her_words(huds, user_input, generate, session_id)
        how = "her choice"
        if not words:
            logger.info("Listen closely: nothing she wants to listen for")
            return None
    lines = listen(payloads, words)
    if not lines:
        logger.info("Listen closely: her hearing couldn't be reached for %s", words)
        return None
    text = "\n".join(lines)
    # Beside her hearing's own line, just before the question (prompt_builder
    # with_hud): there she used it (held-out "is that a X?", right sound 48/50
    # vs 44/50 with it in the system prompt, 43/50 without it).
    hud = next((df for df in (content.data_fields or []) if getattr(df, "key", "") == "audio_hud"
                and isinstance(getattr(df, "value", None), list)), None)
    if hud is not None:
        hud.value = list(hud.value) + lines
    else:
        from gaia_common.protocols.cognition_packet import DataField
        content.data_fields.append(DataField(key="audio_hud", value=list(lines)))
    logger.info("Listen closely (%s): %s", how, text[:240])
    return text
