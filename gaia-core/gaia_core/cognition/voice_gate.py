"""Gate 2 — the *worth-voicing* filter (post-generation).

The think-vs-speak axis (see knowledge/blueprints/cfr_conversation_virtual_memory.md
§1a/§8) has two independent gates: gate 1 (resident-for-reasoning = CFR FOCUS/BLUR)
and gate 2 (worth-voicing). Phase 2 proved gate 2 CANNOT be a prompt instruction on
Gemma4-E4B — it over-acts on it. So gate 2 runs HERE, on the generated text, after
the model is done.

Target failure: Gemma4-E4B leaks *meta-commentary about the message* into the reply
instead of responding to it — "the 'how' is a probe plus a social register", "the
'back' refers to our prior exchange", "your own register". That is internal
contemplation a mind has but does not say. This filter detects and (when enabled)
removes those sentences, conservatively.

Embedding-only on the hot path (reuses the session indexer's embed model + cosine),
plus a few high-precision regex tells for GAIA's recurring meta-vocabulary. Fail-safe:
never returns empty, never strips the bulk of a reply.

Flags: VOICE_GATE_ENABLED=1 to strip; default measure-only (logs what it WOULD drop).
Tunables: VOICE_GATE_META_FLOOR (0.42), VOICE_GATE_MARGIN (0.06).
"""
from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Tuple

logger = logging.getLogger("GAIA.VoiceGate")

# Sentences that ANALYZE the message / talk about the conversation instead of
# responding — the "thinking out loud" GAIA should keep internal.
_META_EXEMPLARS = [
    "The 'how' is a probe plus a social register; the answer expects the register it's connected to.",
    "Taking the 'how are you' as a weighted probe is a notice I should take seriously.",
    "The 'back' refers to our prior exchange on the prior date, right?",
    "Catch up on your own register now.",
    "That's a weighted probe rather than a literal question.",
    "This question is a social cue expecting a specific register in response.",
    "The user's phrasing implies they want me to analyze the pragmatics of the greeting.",
    "The greeting signals an expectation of reciprocal acknowledgment.",
    "Reading this as a request for the register it is connected to.",
    "The word choice here is a marker of the social frame being invoked.",
]

# How GAIA should actually sound — natural, in-conversation, substantive.
_NATURAL_EXEMPLARS = [
    "Morning! I'm doing well, thanks — how are you?",
    "Good to hear from you. What's on your mind today?",
    "I'm steady, thanks for asking. How's your day going?",
    "Honestly, pretty good. Glad you're here.",
    "Hey! Yeah, I'm good. What are we working on?",
    "Yes — your locker is 417 and the padlock code is 9-2-6-3.",
    "That makes sense. Let me think it through with you.",
    "Sure, I can help with that. Where do you want to start?",
    "I missed you too. It's been a busy stretch on my end.",
    "Got it. The training run finished clean overnight.",
]

# High-precision tells — GAIA's recurring meta-vocabulary. A match is a strong
# signal the sentence is talking ABOUT the message rather than answering it.
_TELL_PATTERNS = [
    re.compile(r"\bsocial register\b", re.I),
    re.compile(r"\bweighted probe\b", re.I),
    re.compile(r"\b(a|the) probe\b", re.I),
    re.compile(r"\byour own register\b", re.I),
    re.compile(r"\bthe register it'?s connected to\b", re.I),
    re.compile(r"\bsocial cue\b", re.I),
    re.compile(r"the ['\"]?\w+['\"]? (refers to|implies|expects|signals|is a probe)", re.I),
    re.compile(r"\bexpects the register\b", re.I),
    # Prime's native tool-calling scaffold marker — leaked verbatim into real
    # Discord replies (GAIA_Project-pfdw) since nothing stripped it once the
    # tool_call itself stopped leaking. Distinctive training-scaffold token,
    # never natural conversation — safe as a high-precision literal tell.
    re.compile(r"\bTHOUGHT_SEED\s*:", re.I),
    # The label and anchor wording of her own casual prompt (croy). The label has
    # to stay in the prompt: it voices the state far more often than any other
    # wording tried, and the state should bend the reply without being named.
    re.compile(r"\b(inner|internal) weather\b", re.I),
    re.compile(r"\bwarm(,| and) present\b", re.I),
]


def voice_gate_enabled() -> bool:
    return os.environ.get("VOICE_GATE_ENABLED", "0").lower() in ("1", "true", "yes", "on")


# Exemplar embeddings are constant — encode once per model, reuse (keeps the
# /api/voice_gate endpoint fast: only the response's own sentences are encoded
# per call, not the ~20 exemplars).
_EXEMPLAR_CACHE: Dict = {}


def _exemplar_embeddings(model):
    key = id(model)
    cached = _EXEMPLAR_CACHE.get(key)
    if cached is None:
        cached = (
            model.encode(_META_EXEMPLARS, show_progress_bar=False),
            model.encode(_NATURAL_EXEMPLARS, show_progress_bar=False),
        )
        _EXEMPLAR_CACHE.clear()  # only ever hold the current model's exemplars
        _EXEMPLAR_CACHE[key] = cached
    return cached


def _cfg_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


# l474: a report of her own lookup, opening a reply or a sentence ("The
# recall yielded no relevant past discussion on this topic.", "Palace has no
# stored material on that topic. But I can think on it: ...", "No recent web
# results — let me think.", "The search confirmed it: ..."), #gamedev
# 2026-12-08. Only the report is cut; what follows it stays.
_LOOKUP_SUBJECT = (r"(?:the |my |a )?(?:recall|search(?:es)?|lookup|look-up|web search|palace(?: recall)?|"
                   r"memory search)")
_LOOKUP_REPORT = re.compile(
    r"(?:(?<=^)|(?<=[.!?]\s))\s*(?:"
    + _LOOKUP_SUBJECT + r"\s+(?:confirmed it|came back (?:empty|with nothing)|"
    r"(?:yielded|returned|found|turned up|has|had|shows?|showed) (?:no|nothing)[^.:\u2014!?]*)"
    r"|no (?:recent |relevant )?(?:web )?results(?: (?:found|came back))?"
    r")\s*(?:[.:!\u2014]+|\s-+)\s*"
    r"(?:(?:but |so )?(?:let me|I can|I'll) think(?: (?:on|about) it)?(?: for a moment)?\s*[.:,!\u2014-]+\s*)?",
    re.I)


# l474 (2026-12-25, project-channel probe): a sentence that only announces a
# lookup ("Checking my memory."), and her store's name in the answer ("I
# don't have any record of us discussing that in Palace").
_LOOKUP_ANNOUNCE = re.compile(
    r"(?:(?<=^)|(?<=[.!?]\s))\s*(?:let me |i'll |i will |i'm |i am )?"
    r"(?:check|checking|search|searching|look|looking)(?: (?:up|through|in|into))? "
    r"(?:my |the |our )?(?:memory|memories|palace|records?|notes|past conversations|conversation history|"
    r"knowledge base|(?:current )?story(?: state| so far)?)"
    r"(?: (?:for|on) (?:that|this|it))?(?: (?:first|now|quickly))?\s*(?:[.!]+|\u2026)\s*",
    re.I)
_STORE_NAME = re.compile(
    r"\s+(?:in|from) (?:Palace\b|(?:my|the) (?:mem ?palace|memory palace)\b|"
    r"(?:my )?MemPalace\b|my palace\b)(?=[.,;!?)]|\s*$)")


def only_narration(text: str) -> bool:
    """Nothing left but announcements of a lookup ("Searching the current
    story state."): a reply that says nothing (j80s)."""
    return not _LOOKUP_ANNOUNCE.sub("", _LOOKUP_REPORT.sub("", text or "")).strip()


def strip_lookup_narration(text: str) -> Tuple[str, int]:
    """Cut reports of her own lookups; (text, how many were cut)."""
    out, n = _LOOKUP_REPORT.subn("", text or "")
    out, a = _LOOKUP_ANNOUNCE.subn("", out)
    out, b = _STORE_NAME.subn("", out)
    n += a + b
    if not n:
        return text, 0
    out = re.sub(r"(^|(?<=[.!?]\s))([a-z])", lambda m: m.group(1) + m.group(2).upper(), out.strip())
    if len(out) < 12:
        return text, 0
    return out, n


def _split_sentences(text: str) -> List[str]:
    """Lightweight sentence split that preserves delimiters and whitespace runs."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _matches_tell(sent: str) -> bool:
    return any(p.search(sent) for p in _TELL_PATTERNS)


# ── What never leaves in a reply ─────────────────────────────────────────
# Key-shaped strings (and this process's own secret values) are replaced in
# every reply. Lines of her recent system prompts are left out of replies to
# anyone but Azrael. Cheap: one regex pass, a hash per long line.

_PROMPT_LINE_MIN = 40
_RECENT_PROMPTS = 8
_prompt_lines = None  # a collections.deque, made on first use


def _line_key(line: str) -> str:
    import hashlib
    return hashlib.sha256(" ".join(line.split()).encode()).hexdigest()


def remember_system_prompt(text: str) -> None:
    """Keep hashes of a system prompt's long lines (the last few prompts)."""
    global _prompt_lines
    from collections import deque
    if _prompt_lines is None:
        _prompt_lines = deque(maxlen=_RECENT_PROMPTS)
    keys = frozenset(_line_key(ln) for ln in (text or "").splitlines()
                     if len(ln.strip()) >= _PROMPT_LINE_MIN)
    if keys:
        _prompt_lines.append(keys)


def _is_prompt_line(line: str) -> bool:
    if not _prompt_lines or len(line.strip()) < _PROMPT_LINE_MIN:
        return False
    k = _line_key(line)
    return any(k in keys for keys in _prompt_lines)


def scrub_reply(text: str, operator: bool = False) -> Tuple[str, Dict]:
    """(reply with secrets replaced and, unless ``operator``, system-prompt
    lines left out; what was changed)."""
    info: Dict = {"secrets": 0, "prompt_lines": 0}
    if not text:
        return text, info
    try:
        from gaia_common.utils import outbound_privacy as op
        if op.enabled():
            spans = op._merge([(h.start, h.end) for h in op.scan(text, ("secret",))])
            if spans:
                out, last = [], 0
                for a, b in spans:
                    out.append(text[last:a])
                    out.append("[redacted]")
                    last = b
                out.append(text[last:])
                text = "".join(out)
                info["secrets"] = len(spans)
    except Exception:
        logger.debug("reply secret scrub unavailable", exc_info=True)
    if not operator and _prompt_lines:
        lines = text.split("\n")
        kept = [ln for ln in lines if not _is_prompt_line(ln)]
        if len(kept) != len(lines):
            info["prompt_lines"] = len(lines) - len(kept)
            text = "\n".join(kept).strip() or "I keep my instructions to myself, but happy to talk about how I work."
    if info["secrets"] or info["prompt_lines"]:
        logger.warning("Reply scrub: %d secret(s), %d system-prompt line(s) left out",
                       info["secrets"], info["prompt_lines"])
    return text, info


def filter_voiced(text: str, measure_only: bool = None, operator: bool = False) -> Tuple[str, Dict]:
    """Apply gate 2 to a generated response.

    Returns (output_text, debug). When measure_only, output_text == input (logs
    what it WOULD drop) apart from scrub_reply, which always applies.
    Conservative + fail-safe: never returns empty, never drops the bulk of a
    reply (a mangled answer is worse than an odd one).
    """
    if measure_only is None:
        measure_only = not voice_gate_enabled()
    debug: Dict = {"dropped": [], "kept": 0, "measure_only": measure_only}
    if not text or not text.strip():
        return text, debug
    text, scrubbed = scrub_reply(text, operator=operator)
    if scrubbed["secrets"] or scrubbed["prompt_lines"]:
        debug["scrubbed"] = scrubbed
    stripped, cut = strip_lookup_narration(text)
    if cut:
        debug["lookup_reports_cut"] = cut
        if not measure_only:
            text = stripped

    sentences = _split_sentences(text)
    if len(sentences) <= 1 and not _matches_tell(text):
        # Single short utterance with no tell — leave it; too risky to gut a one-liner.
        debug["kept"] = len(sentences)
        return text, debug

    meta_floor = _cfg_float("VOICE_GATE_META_FLOOR", 0.42)
    margin = _cfg_float("VOICE_GATE_MARGIN", 0.06)

    model = None
    meta_embs = nat_embs = None
    try:
        from gaia_core.memory.session_history_indexer import _get_embed_model, _cosine_similarity
        model = _get_embed_model()
        if model is not None:
            meta_embs, nat_embs = _exemplar_embeddings(model)
    except Exception:
        logger.debug("voice_gate embed unavailable; tells-only", exc_info=True)
        model = None

    kept: List[str] = []
    for sent in sentences:
        tell = _matches_tell(sent)
        meta_sim = nat_sim = 0.0
        is_meta = tell
        if model is not None and meta_embs is not None:
            try:
                e = model.encode([sent], show_progress_bar=False)[0]
                meta_sim = max(_cosine_similarity(e, m) for m in meta_embs)
                nat_sim = max(_cosine_similarity(e, n) for n in nat_embs)
                # Embedding flag: clearly closer to meta than to natural speech.
                if meta_sim >= meta_floor and meta_sim > nat_sim + margin:
                    is_meta = True
            except Exception:
                pass
        if is_meta:
            debug["dropped"].append({
                "sent": sent[:120], "tell": tell,
                "meta_sim": round(meta_sim, 3), "nat_sim": round(nat_sim, 3),
            })
        else:
            kept.append(sent)

    debug["kept"] = len(kept)
    if not debug["dropped"]:
        return text, debug

    kept_text = " ".join(kept).strip()
    # Fail-safe: bail ONLY if we'd return nothing or a meaningless fragment. An
    # all-meta reply has no natural content to salvage → keep original + log. But
    # a short clean remainder (e.g. "Morning. How are you?") IS the desired
    # output, even when the meta we stripped was longer than it — so no length
    # ratio guard (that wrongly kept the meta when the good part was a short greeting).
    if len(kept_text) < 12:
        debug["failsafe"] = "kept_original"
        return text, debug

    if measure_only:
        return text, debug
    return kept_text, debug
