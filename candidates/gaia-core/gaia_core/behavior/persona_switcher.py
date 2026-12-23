# app/behavior/persona_switcher.py
"""
This module contains the logic for dynamically switching GAIA's persona based on user intent.
"""

import json
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

from gaia_common.utils.message_shape import asking_text

logger = logging.getLogger("GAIA.PersonaSwitcher")


def _normalize_text(text: str) -> str:
    """Normalize Unicode text to ASCII for keyword matching.

    Converts special characters like æ → ae, ē → e, etc.
    """
    # NFKD normalization decomposes characters (e.g., ē → e + combining macron)
    normalized = unicodedata.normalize('NFKD', text)
    # Remove combining characters (accents, macrons, etc.) and keep base letters
    ascii_text = ''.join(c for c in normalized if not unicodedata.combining(c))
    # Handle special ligatures that NFKD doesn't decompose fully
    ascii_text = ascii_text.replace('æ', 'ae').replace('Æ', 'AE')
    ascii_text = ascii_text.replace('œ', 'oe').replace('Œ', 'OE')
    return ascii_text

# Keyword mappings for persona detection
PERSONA_KEYWORDS = {
    "dnd_player_assistant": [
        "d&d", "dnd", "character sheet", "spell", "strauthauk", "axuraud",
        "rupert", "dungeon master", "player character", "braeneage", "heimr",
        # Special character variants for Braeneage/Brænēage
        "brænēage", "brǣnēage", "braenēage", "brænage",
    ],
}

def _has_keyword(input_lower: str, input_normalized: str, keyword: str) -> bool:
    """A keyword as a whole word or phrase: "spell" in "spelling" put a dev
    journal into the D&D persona (5qv4)."""
    pattern = r"(?<!\w)" + re.escape(keyword) + r"s?(?!\w)"  # "spells" still counts
    return bool(re.search(pattern, input_lower) or re.search(pattern, input_normalized))


# Default personas directory - matches GAIA configuration
PERSONAS_DIR = os.environ.get("GAIA_PERSONAS_DIR", "/knowledge/personas")


def _load_persona_config(persona_name: str) -> Optional[dict]:
    """Load persona configuration from JSON file."""
    # Try nested structure first: personas/<name>/<name>_persona.json
    nested_path = os.path.join(PERSONAS_DIR, persona_name, f"{persona_name}_persona.json")
    # Then try simple structure: personas/<name>.json
    simple_path = os.path.join(PERSONAS_DIR, f"{persona_name}.json")

    for path in [nested_path, simple_path]:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load persona config from {path}: {e}")
    return None


def get_knowledge_base_for_persona(persona_name: str) -> Optional[str]:
    """
    Get the knowledge_base_name from a persona's configuration file.

    Args:
        persona_name: The name of the persona.

    Returns:
        The knowledge_base_name if configured, None otherwise.
    """
    config = _load_persona_config(persona_name)
    if config:
        kb_name = config.get("knowledge_base_name")
        if kb_name:
            logger.debug(f"Persona '{persona_name}' uses knowledge base: {kb_name}")
            return kb_name
    return None


def get_persona_for_knowledge_base(kb_name: str) -> Optional[str]:
    """
    Reverse lookup: given a knowledge base name, find the persona that uses it.

    Searches all persona config files for one whose knowledge_base_name matches.
    Returns the persona name, or None if no match found.
    """
    # Check configured personas first (fast path)
    for persona_name in PERSONA_KEYWORDS:
        persona_kb = get_knowledge_base_for_persona(persona_name)
        if persona_kb and persona_kb == kb_name:
            logger.debug(f"Reverse lookup: KB '{kb_name}' → persona '{persona_name}'")
            return persona_name

    # Scan persona directory for any persona with this KB
    try:
        personas_path = Path(PERSONAS_DIR)
        if personas_path.is_dir():
            for entry in personas_path.iterdir():
                name = entry.stem if entry.is_file() else entry.name
                if name in PERSONA_KEYWORDS:
                    continue  # Already checked above
                persona_kb = get_knowledge_base_for_persona(name)
                if persona_kb and persona_kb == kb_name:
                    logger.debug(f"Reverse lookup (scan): KB '{kb_name}' → persona '{name}'")
                    return name
    except Exception as e:
        logger.debug(f"Reverse lookup scan failed: {e}")

    return None


def get_persona_overlay_text(persona_name: str) -> Optional[str]:
    """Build the system-prompt overlay for a persona — its template + bullet
    instructions joined into a single block. Used by both build_from_packet
    (full pipeline) and _escalate_slim_response so the same identity rules
    apply regardless of which path generates the reply.

    Returns None if the persona has no template/instructions to overlay.
    """
    cfg = _load_persona_config(persona_name)
    if not cfg:
        return None
    parts: list = []
    template = cfg.get("template") or ""
    if template:
        parts.append(template)
    instructions = cfg.get("instructions") or []
    if isinstance(instructions, list) and instructions:
        parts.append("\n".join(f"• {line}" for line in instructions))
    if not parts:
        return None
    return label_role("\n\n".join(parts), cfg.get("name") or persona_name)


def label_role(text: str, persona_name: str) -> str:
    """Mark a persona as a role she takes on, not who she is.

    Her identity is in her weights (Core V3, Prime v2b); putting it in the
    prompt never took. What the prompt can do is say which part is the
    costume: the role is framed as one GAIA wears for this conversation and
    stated after her identity, which stays a plain fact."""
    label = persona_name.replace("_", " ")
    return (
        f"— Role for this conversation: {label} —\n"
        "You are GAIA. In this conversation you also take on the role below; "
        "you remain yourself underneath it.\n\n"
        f"{text}\n"
        "— End of role —"
    )


def get_persona_overlay_for_kb(kb_name: str) -> Optional[str]:
    """Resolve a KB name to its owning persona, then return the overlay."""
    persona_name = get_persona_for_knowledge_base(kb_name)
    if not persona_name:
        return None
    return get_persona_overlay_text(persona_name)


def get_available_knowledge_bases() -> list:
    """Return list of configured knowledge base names from gaia_constants.json."""
    try:
        from gaia_core.config import get_config
        config = get_config()
        kbs = config.constants.get("KNOWLEDGE_BASES", {})
        return list(kbs.keys())
    except Exception as e:
        logger.warning("Failed to read KNOWLEDGE_BASES from config: %s", e)
        return ["dnd_campaign", "system", "blueprints", "general"]


def get_persona_for_request(
    user_input: str,
    embed_model=None,
    config=None,
) -> Tuple[str, Optional[str]]:
    """
    Determines the appropriate persona and knowledge base for a given user request.

    Detection layers (first match wins):
      1. Keyword match against PERSONA_KEYWORDS (fast, deterministic)
      2. Embedding-based classification against persona_exemplars.json
         (when ``embed_model`` is provided and the classifier reaches
         confidence threshold) — handles paraphrasing, typos, novel
         entity names not in the keyword set.
      3. Default to "dev" persona.

    The keyword path stays primary so existing well-anchored phrases
    keep their fast path. The embed fallback widens the net for
    queries like "What's the deal with BlueShot crystals?" where no
    keyword fires but the topic is unmistakably D&D.

    Args:
        user_input: The user's message.
        embed_model: Optional SentenceTransformer instance for
            embedding-based fallback. When None, only keyword match
            is attempted.
        config: Optional config dict for the embed classifier. Reads
            ``EMBED_PERSONA.confidence_threshold`` and
            ``EMBED_PERSONA.enabled`` if present.

    Returns:
        A tuple of (persona_name, knowledge_base_name).
    """
    # The person's own words, not a document they pasted (5qv4).
    user_input = asking_text(user_input)
    input_lower = user_input.lower()
    # Normalize special characters for matching (æ→ae, ē→e)
    input_normalized = _normalize_text(input_lower)

    # Layer 1: keyword match
    for persona_name, keywords in PERSONA_KEYWORDS.items():
        if any(_has_keyword(input_lower, input_normalized, kw) for kw in keywords):
            logger.info(f"Persona keyword match: '{persona_name}'")
            knowledge_base_name = get_knowledge_base_for_persona(persona_name)
            return persona_name, knowledge_base_name

    # Layer 2: embed classifier fallback (only if model + config allow)
    if embed_model is not None:
        embed_cfg: Dict[str, Any] = {}
        try:
            if config is not None:
                embed_cfg = (config.constants if hasattr(config, "constants") else config).get("EMBED_PERSONA", {}) or {}
        except Exception:
            embed_cfg = {}
        if embed_cfg.get("enabled", True):
            try:
                from gaia_core.cognition.nlu.embed_persona_classifier import EmbedPersonaClassifier
                clf = EmbedPersonaClassifier.instance()
                if not clf.ready:
                    clf.initialise(embed_model, config=embed_cfg)
                if clf.ready:
                    threshold = float(embed_cfg.get("confidence_threshold", 0.45))
                    persona_label, score = clf.classify(user_input, confidence_threshold=threshold)
                    if persona_label:
                        # Guard against false-positive embed matches for roleplay personas
                        if persona_label == "dnd_player_assistant":
                            dnd_kws = PERSONA_KEYWORDS.get("dnd_player_assistant", [])
                            has_kw = any(_has_keyword(input_lower, input_normalized, kw) for kw in dnd_kws)
                            if not has_kw and score < 0.75:
                                logger.info(
                                    "Persona embed matched 'dnd_player_assistant' (score=%.3f) but query lacks D&D keywords — ignoring false positive",
                                    score,
                                )
                                persona_label = None
                        if persona_label:
                            logger.info(
                                "Persona embed match: '%s' (score=%.3f, no keyword hit)",
                                persona_label, score,
                            )
                            knowledge_base_name = get_knowledge_base_for_persona(persona_label)
                            return persona_label, knowledge_base_name
            except Exception:
                logger.debug("Persona embed classifier failed (non-fatal)", exc_info=True)

    # Layer 3: default
    default_persona = "dev"
    default_kb = get_knowledge_base_for_persona(default_persona)
    return default_persona, default_kb


# 2026-11-17: in a campaign conversation, "There are native humanoids all over
# the place... the nation is called Brennmark" names no D&D keyword and scores
# under the classifier's threshold, so the persona fell back to "dev" one turn
# after "D&D" picked the campaign one. Once a knowledge-base persona is chosen
# in a session it stays for STICKY_PERSONA_MINUTES on any message whose top
# label (at any score) is still that persona. A miss doesn't end it; time does.
STICKY_PERSONA_MINUTES = 120


def sticky_persona(prev, user_input: str, embed_model=None, config=None, now=None):
    """(persona, kb) to keep from ``prev`` = {"persona", "kb", "at"}, or None."""
    from datetime import datetime, timezone
    if not prev or not prev.get("persona") or not prev.get("kb") or embed_model is None:
        return None
    now = now or datetime.now(timezone.utc)
    try:
        at = datetime.fromisoformat(prev["at"])
    except Exception:
        return None
    if (now - at).total_seconds() > STICKY_PERSONA_MINUTES * 60:
        return None
    try:
        from gaia_core.cognition.nlu.embed_persona_classifier import EmbedPersonaClassifier
        clf = EmbedPersonaClassifier.instance()
        if not clf.ready:
            cfg = {}
            if config is not None:
                cfg = (config.constants if hasattr(config, "constants") else config).get("EMBED_PERSONA", {}) or {}
            clf.initialise(embed_model, config=cfg)
        if not clf.ready:
            return None
        label, _score = clf.classify(asking_text(user_input), confidence_threshold=0.0)
    except Exception:
        logger.debug("sticky persona check failed", exc_info=True)
        return None
    return (prev["persona"], prev["kb"]) if label == prev["persona"] else None
