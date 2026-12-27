"""
Semantic Probe — Pre-cognition vector lookup for context discovery.

Runs BEFORE intent detection and persona selection. Extracts interesting
phrases from user input, probes all indexed vector collections, and returns
hits that inform downstream routing (persona, intent, RAG, prompt building).

Design doc: /knowledge/Dev_Notebook/2026-02-10_semantic_probe_plan.md
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from gaia_common.utils.message_shape import asking_text

logger = logging.getLogger("GAIA.SemanticProbe")


# ---------------------------------------------------------------------------
# Configuration — reads from gaia_constants.json SEMANTIC_PROBE section,
# falls back to hardcoded defaults if config is unavailable.
# ---------------------------------------------------------------------------
def _load_probe_config() -> Dict:
    """Load SEMANTIC_PROBE config from gaia_constants, with safe fallback."""
    # rdq1.12: this imported gaia_common.config.config_manager, which doesn't
    # exist; the except hid it, so none of SEMANTIC_PROBE ever applied (the
    # threshold stayed at 0.55, where no question about her reached it).
    try:
        from gaia_common.config import get_config
        cfg = get_config()
        return cfg.constants.get("SEMANTIC_PROBE", {})
    except Exception:
        logger.warning("SemanticProbe: SEMANTIC_PROBE config unavailable; using defaults", exc_info=True)
        return {}


_PROBE_CFG = _load_probe_config()

# ---------------------------------------------------------------------------
# Common-word filter: skip these when extracting "interesting" phrases.
# Kept deliberately small — we want over-inclusion rather than missed entities.
# ---------------------------------------------------------------------------
_COMMON_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
    "must", "it", "its", "i", "me", "my", "we", "us", "our", "you",
    "your", "he", "him", "his", "she", "her", "they", "them", "their",
    "this", "that", "these", "those", "what", "which", "who", "whom",
    "how", "when", "where", "why", "if", "then", "so", "not", "no",
    "yes", "all", "each", "every", "any", "some", "just", "about",
    "up", "out", "into", "over", "after", "before", "between", "under",
    "again", "there", "here", "once", "also", "very", "much", "more",
    "most", "only", "than", "too", "now", "get", "got", "go", "went",
    "come", "came", "make", "made", "take", "took", "know", "knew",
    "think", "thought", "say", "said", "tell", "told", "give", "gave",
    "see", "saw", "look", "find", "found", "want", "like", "new",
    "old", "good", "bad", "first", "last", "long", "great", "little",
    "own", "other", "right", "still", "try", "use", "even", "back",
    "way", "well", "because", "thing", "things", "many", "then", "them",
    "same", "different", "around", "help", "through", "while", "such",
    "let", "keep", "end", "does", "set", "put", "kind", "off", "both",
    "down", "ask", "going", "show", "mean", "part", "place", "people",
    "really", "actually", "already", "though", "yet", "during",
    # Chat/command words GAIA sees frequently
    "hey", "hi", "hello", "gaia", "please", "thanks", "thank",
    "okay", "ok", "sure", "yeah", "yep", "nope",
    "what's", "what", "happened", "tell", "me", "about", "did",
    "can", "you", "do", "anything",
    # Words that appear conversational but aren't entities
    "system", "logs", "check", "update", "updated", "today", "yesterday",
    "tomorrow", "time", "work", "working", "start", "stop", "run", "running",
    "read", "write", "send", "change", "changed", "move", "moved",
    "talk", "talking", "context", "information", "question", "answer",
    "character", "sheet", "spell", "spells", "level", "prepared",
    "weather", "status", "error", "message", "problem", "issue",
    "build", "test", "deploy", "server", "file", "folder", "data",
    "config", "setting", "settings", "option", "options", "feature",
    "code", "function", "class", "method", "module", "package",
    "name", "number", "type", "list", "item", "value", "result",
})

# Max phrases to embed per probe (performance cap)
_MAX_PHRASES = _PROBE_CFG.get("max_phrases", 8)

# Min phrase length (skip noise)
_MIN_PHRASE_LEN = _PROBE_CFG.get("min_phrase_len", 3)

# Similarity threshold — below this, a hit is noise.
# 0.55 filters out spurious matches (e.g. "GAIA" matching blueprints at 0.54)
# while still catching genuine domain queries.
# Calibrated 2026-12-03 (rdq1.12, all-MiniLM-L6-v2): 41 questions the
# collections answer, 24 everyday messages. 0.40: 19/39 to the right
# collection, 5 to another of her own, 0/24 everyday messages matched;
# 0.35 matched 2 everyday messages, 0.55 found 4/39.
SIMILARITY_THRESHOLD = _PROBE_CFG.get("similarity_threshold", 0.40)

# Short-circuit: skip probe for these reflex commands
_REFLEX_COMMANDS = frozenset({"exit", "quit", "bye", "help", "h", "status", "list_tools", ""})

# Min word count to bother probing
_MIN_WORDS = _PROBE_CFG.get("min_words_to_probe", 3)

# Cache TTL in turns
_CACHE_MAX_AGE = _PROBE_CFG.get("cache_max_age_turns", 10)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ProbeHit:
    """A single vector match from the probe."""
    phrase: str              # The extracted phrase that matched
    collection: str          # Which knowledge base (e.g. "dnd_campaign")
    chunk_text: str          # Matched chunk (truncated)
    similarity: float        # Cosine similarity score
    filename: str            # Source document filename
    chunk_idx: int = 0       # Position in source document
    confidence_tier: str = ""  # Epistemic confidence tier (e.g. "verified", "curated")

    def to_dict(self) -> dict:
        d = {
            "phrase": self.phrase,
            "collection": self.collection,
            "chunk_text": self.chunk_text[:300],
            "similarity": round(self.similarity, 4),
            "filename": self.filename,
            "chunk_idx": self.chunk_idx,
        }
        if self.confidence_tier:
            d["confidence_tier"] = self.confidence_tier
        return d


@dataclass
class SemanticProbeResult:
    """Aggregated result from probing all collections."""
    hits: List[ProbeHit] = field(default_factory=list)
    primary_collection: Optional[str] = None
    supplemental_collections: List[str] = field(default_factory=list)
    probe_time_ms: float = 0.0
    phrases_tested: List[str] = field(default_factory=list)
    from_cache: int = 0
    probe_strength: str = ""  # "strong", "moderate", "weak", or "" (no primary)
    # o9dh/saq3: these were only ever set dynamically via
    # `result.cil_grounding = getattr(result, "cil_grounding", {})`
    # elsewhere in this module (worked at runtime -- dataclasses allow
    # arbitrary instance attrs -- but were invisible to to_dict(), so any
    # consumer relying on the serialized dict silently lost this data).
    # Declared properly now; agent_core.py's existing hasattr/getattr
    # reads of these still work unchanged.
    cil_grounding: Optional[Dict[str, Any]] = None
    web_grounding: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        return {
            "hits": [h.to_dict() for h in self.hits],
            "primary_collection": self.primary_collection,
            "supplemental_collections": self.supplemental_collections,
            "probe_time_ms": round(self.probe_time_ms, 2),
            "phrases_tested": self.phrases_tested,
            "from_cache": self.from_cache,
            "probe_strength": self.probe_strength,
            "cil_grounding": self.cil_grounding,
            "web_grounding": self.web_grounding,
        }

    @property
    def has_hits(self) -> bool:
        return len(self.hits) > 0

    def to_metrics_dict(self) -> Dict:
        """Produce a compact metrics summary for CognitionPacket.metrics.semantic_probe."""
        if not self.hits:
            return {
                "skipped": not self.phrases_tested,
                "phrases_extracted": len(self.phrases_tested),
                "total_hits": 0,
                "probe_time_ms": round(self.probe_time_ms, 2),
                "from_cache": self.from_cache,
            }

        sims = [h.similarity for h in self.hits]
        collections_hit = list({h.collection for h in self.hits})
        unique_phrases_matched = len({h.phrase.lower() for h in self.hits})

        return {
            "skipped": False,
            "phrases_extracted": len(self.phrases_tested),
            "phrases_matched": unique_phrases_matched,
            "total_hits": len(self.hits),
            "primary_collection": self.primary_collection,
            "supplemental_collections": self.supplemental_collections,
            "probe_strength": self.probe_strength,
            "collections_hit": len(collections_hit),
            "similarity_avg": round(sum(sims) / len(sims), 4),
            "similarity_max": round(max(sims), 4),
            "similarity_min": round(min(sims), 4),
            "probe_time_ms": round(self.probe_time_ms, 2),
            "from_cache": self.from_cache,
            "threshold": SIMILARITY_THRESHOLD,
        }


@dataclass
class SessionProbeCache:
    """Per-session cache of phrase → probe hits with turn-based eviction."""
    phrase_hits: Dict[str, List[ProbeHit]] = field(default_factory=dict)
    turn_ages: Dict[str, int] = field(default_factory=dict)
    current_turn: int = 0
    max_age: int = _CACHE_MAX_AGE

    def get(self, phrase: str) -> Optional[List[ProbeHit]]:
        """Return cached hits if phrase is cached and not expired."""
        if phrase in self.phrase_hits:
            age = self.current_turn - self.turn_ages.get(phrase, 0)
            if age <= self.max_age:
                return self.phrase_hits[phrase]
            else:
                # Expired — evict
                del self.phrase_hits[phrase]
                del self.turn_ages[phrase]
        return None

    def put(self, phrase: str, hits: List[ProbeHit]):
        """Cache hits for a phrase at the current turn."""
        self.phrase_hits[phrase] = hits
        self.turn_ages[phrase] = self.current_turn

    def advance_turn(self):
        """Increment turn counter and evict stale entries."""
        self.current_turn += 1
        expired = [p for p, t in self.turn_ages.items()
                   if self.current_turn - t > self.max_age]
        for p in expired:
            self.phrase_hits.pop(p, None)
            self.turn_ages.pop(p, None)


@dataclass
class ProbeSessionStats:
    """Cumulative probe effectiveness stats for a session."""
    total_probes: int = 0
    probes_with_hits: int = 0
    probes_skipped: int = 0
    total_hits: int = 0
    total_phrases_extracted: int = 0
    total_phrases_matched: int = 0
    total_probe_time_ms: float = 0.0
    total_cache_hits: int = 0
    collections_seen: Dict[str, int] = field(default_factory=dict)  # collection → hit count

    def record(self, result: 'SemanticProbeResult', was_skipped: bool = False):
        """Record stats from a single probe invocation."""
        self.total_probes += 1
        if was_skipped:
            self.probes_skipped += 1
            return
        self.total_phrases_extracted += len(result.phrases_tested)
        self.total_probe_time_ms += result.probe_time_ms
        self.total_cache_hits += result.from_cache
        if result.has_hits:
            self.probes_with_hits += 1
            self.total_hits += len(result.hits)
            self.total_phrases_matched += len({h.phrase.lower() for h in result.hits})
            for h in result.hits:
                self.collections_seen[h.collection] = self.collections_seen.get(h.collection, 0) + 1

    @property
    def hit_rate(self) -> float:
        """Fraction of non-skipped probes that found at least one hit."""
        active = self.total_probes - self.probes_skipped
        return self.probes_with_hits / active if active > 0 else 0.0

    @property
    def avg_probe_time_ms(self) -> float:
        active = self.total_probes - self.probes_skipped
        return self.total_probe_time_ms / active if active > 0 else 0.0

    def to_dict(self) -> Dict:
        return {
            "total_probes": self.total_probes,
            "probes_with_hits": self.probes_with_hits,
            "probes_skipped": self.probes_skipped,
            "hit_rate": round(self.hit_rate, 4),
            "total_hits": self.total_hits,
            "total_phrases_extracted": self.total_phrases_extracted,
            "total_phrases_matched": self.total_phrases_matched,
            "avg_probe_time_ms": round(self.avg_probe_time_ms, 2),
            "total_cache_hits": self.total_cache_hits,
            "collections_seen": self.collections_seen,
        }


# Per-session cache instances (session_id → cache)
_session_caches: Dict[str, SessionProbeCache] = {}

# Per-session stats (session_id → stats)
_session_stats: Dict[str, ProbeSessionStats] = {}


def _get_session_cache(session_id: str) -> SessionProbeCache:
    if session_id not in _session_caches:
        _session_caches[session_id] = SessionProbeCache()
    return _session_caches[session_id]


def _get_session_stats(session_id: str) -> ProbeSessionStats:
    if session_id not in _session_stats:
        _session_stats[session_id] = ProbeSessionStats()
    return _session_stats[session_id]


def get_session_probe_stats(session_id: str) -> Optional[Dict]:
    """Public accessor: return cumulative probe stats for a session, or None."""
    stats = _session_stats.get(session_id)
    return stats.to_dict() if stats else None


# ---------------------------------------------------------------------------
# Phase 1a: Phrase extraction
# ---------------------------------------------------------------------------

def extract_candidate_phrases(text: str) -> List[str]:
    """
    Extract interesting phrases from user input for vector probing.

    Strategy (all pure regex/set ops — no model calls):
    1. Quoted strings — "the Maid", 'BlueShot'
    2. Capitalized sequences — Rogue's End, Tower Faction, Jade Phoenix
    3. D&D notation — AC 15, d20, DC 18
    4. Rare words — words not in the common-word filter

    Returns deduplicated list, capped at _MAX_PHRASES.
    """
    if not text or not text.strip():
        return []

    phrases: List[str] = []
    seen_lower: set = set()

    def _add(phrase: str):
        """Add phrase if it meets minimum length and isn't a duplicate."""
        p = phrase.strip()
        if len(p) >= _MIN_PHRASE_LEN and p.lower() not in seen_lower:
            seen_lower.add(p.lower())
            phrases.append(p)

    # 1. Quoted strings: "foo bar" or 'foo bar'
    # An apostrophe inside a word isn't a quote: "Andy isn't building you, I
    # am. He's" gave the phrase "t building you, I am. He" (2026-11-11).
    for m in re.finditer(r'''"([^"\n]{3,60})"|(?<!\w)'([^'\n]{3,60})'(?!\w)''', text):
        _add(m.group(1) or m.group(2))

    # 2. Capitalized multi-word sequences (proper nouns / named entities)
    #    Matches: "Rogue's End", "Tower Faction", "Jade Phoenix Order",
    #    "UR Machine", "R.S.S. Alice"
    #    Also handles possessives, all-caps words, and acronyms with periods.
    for m in re.finditer(
        r"\b([A-Z][A-Za-z.]+(?:['']\w+)?(?:\s+(?:of|the|and|in|on|at|de|von|van)\s+)?(?:\s+[A-Z][A-Za-z.]+(?:['']\w+)?)+)\b",
        text
    ):
        # Not across a sentence end: "Mission Control. It", "Discord. Andy".
        # mlx8: a part left as one word is a sentence's first word ("Splendid.
        # Do you know..." searched Splendid); single words are step 3's,
        # which skips sentence-initial ones.
        for part in re.split(r"(?<=[a-z]{2})[.!?]\s+", m.group(1)):
            if " " in part.strip():
                _add(part)

    # 3. Single capitalized words that aren't sentence-initial
    #    (sentence-initial words start after . or at position 0)
    #    Skip very common capitalized words.
    words = text.split()
    for i, word in enumerate(words):
        # Strip trailing punctuation for matching
        clean = re.sub(r"[.,!?;:\"']+$", "", word)
        if not clean or len(clean) < _MIN_PHRASE_LEN:
            continue
        # Must start with uppercase
        if not clean[0].isupper():
            continue
        # Skip sentence-initial (index 0, or preceded by sentence-ending punct)
        if i == 0:
            continue
        prev_word = words[i - 1] if i > 0 else ""
        if prev_word and prev_word[-1] in ".!?":
            continue
        # Skip if it's a common word (case-insensitive)
        if clean.lower() in _COMMON_WORDS:
            continue
        # "I've", "I'm", "I'd": the speaker, not a name (mlx8).
        if re.match(r"^I['’]", clean):
            continue
        _add(clean)

    # 4. D&D notation patterns: AC 15, DC 18, d20, 2d6+3, etc.
    for m in re.finditer(r"\b(?:AC|DC|HP|XP)\s*\d+\b", text):
        _add(m.group(0))
    for m in re.finditer(r"\b\d*d\d+(?:[+-]\d+)?\b", text):
        _add(m.group(0))

    # 5. Rare standalone words — words not in common set, at least 4 chars,
    #    all lowercase (catches things like "strauthauk", "heimr", "excalibur")
    for word in words:
        clean = re.sub(r"[.,!?;:\"']+$", "", word).strip()
        if (len(clean) >= 4
                and clean.lower() not in _COMMON_WORDS
                and clean.lower() not in seen_lower
                and clean.isalpha()
                and clean[0].islower()):
            _add(clean)

    # Dedup: remove single words that are substrings of already-extracted
    # multi-word phrases (e.g., "Tower" is redundant when "Tower Faction" exists)
    multi_word = {p.lower() for p in phrases if " " in p}
    if multi_word:
        phrases = [
            p for p in phrases
            if " " in p or not any(p.lower() in mw for mw in multi_word)
        ]

    # Cap at max phrases, preferring earlier (higher-signal) extractions
    return phrases[:_MAX_PHRASES]


# ---------------------------------------------------------------------------
# Phase 1b: Multi-collection probing
# ---------------------------------------------------------------------------

# Map collection name → default epistemic confidence tier (used when
# the vector index entry doesn't carry its own confidence_tier field).
_COLLECTION_TIER_MAP = {
    "system": "verified",
    "blueprints": "curated",
    "dnd_campaign": "curated",
    "research": "researched",
}


def _probe_single_collection(
    phrases: List[str],
    collection_name: str,
    top_k: int = 3,
) -> List[ProbeHit]:
    """
    Probe a single vector collection with the given phrases.

    Uses VectorIndexer.instance() for the collection. Each phrase is queried
    independently and results above SIMILARITY_THRESHOLD are kept.
    """
    try:
        from gaia_common.utils.vector_indexer import VectorIndexer
        indexer = VectorIndexer.instance(collection_name)
    except Exception as e:
        logger.debug(
            "SemanticProbe: could not load VectorIndexer for '%s': %s",
            collection_name, e
        )
        return []

    if not indexer.index.get("docs"):
        logger.debug("SemanticProbe: collection '%s' has empty index", collection_name)
        return []

    fallback_tier = _COLLECTION_TIER_MAP.get(collection_name, "curated")

    hits: List[ProbeHit] = []
    for phrase in phrases:
        try:
            results = indexer.query(phrase, top_k=top_k)
            for r in results:
                score = r.get("score", 0.0)
                if score >= SIMILARITY_THRESHOLD:
                    hits.append(ProbeHit(
                        phrase=phrase,
                        collection=collection_name,
                        chunk_text=r.get("text", "")[:300],
                        similarity=score,
                        filename=r.get("filename", ""),
                        chunk_idx=r.get("idx", 0),
                        confidence_tier=r.get("confidence_tier") or fallback_tier,
                    ))
        except Exception as e:
            logger.debug(
                "SemanticProbe: query failed for phrase '%s' in '%s': %s",
                phrase, collection_name, e
            )
    return hits


def _determine_primary_and_supplemental(
    hits: List[ProbeHit],
) -> Tuple[Optional[str], List[str]]:
    """
    Given all hits across collections, determine primary and supplemental.

    Primary = collection with highest aggregate similarity score.
    Supplemental = other collections that had any hits.
    """
    if not hits:
        return None, []

    # Aggregate score per collection
    collection_scores: Dict[str, float] = {}
    collection_hit_count: Dict[str, int] = {}
    for h in hits:
        collection_scores[h.collection] = collection_scores.get(h.collection, 0.0) + h.similarity
        collection_hit_count[h.collection] = collection_hit_count.get(h.collection, 0) + 1

    # Sort by aggregate score (tie-break on hit count)
    ranked = sorted(
        collection_scores.keys(),
        key=lambda c: (collection_scores[c], collection_hit_count[c]),
        reverse=True,
    )

    primary = ranked[0]
    supplemental = [c for c in ranked[1:]]
    return primary, supplemental


# ---------------------------------------------------------------------------
# Probe strength classification
# ---------------------------------------------------------------------------

# Thresholds loaded from config (with sensible defaults)
_STRONG_SINGLE_HIT_SIM = _PROBE_CFG.get("strong_single_hit_similarity", 0.70)
_STRONG_MIN_HITS = _PROBE_CFG.get("strong_min_hits", 2)
_STRONG_MIN_AVG_SIM = _PROBE_CFG.get("strong_min_avg_similarity", 0.55)
_WEAK_MAX_HITS = _PROBE_CFG.get("weak_max_hits", 1)
_WEAK_MAX_SIM = _PROBE_CFG.get("weak_max_similarity", 0.50)


def _classify_probe_strength(
    hits: List[ProbeHit],
    primary_collection: Optional[str],
) -> str:
    """
    Classify how confident we are that the probe's primary_collection
    is genuinely the right domain for this message.

    Returns: "strong", "moderate", "weak", or "" (no primary).
    """
    if not primary_collection or not hits:
        return ""

    # Filter to hits in the primary collection only
    primary_hits = [h for h in hits if h.collection == primary_collection]
    if not primary_hits:
        return ""

    best_sim = max(h.similarity for h in primary_hits)
    avg_sim = sum(h.similarity for h in primary_hits) / len(primary_hits)
    n_hits = len(primary_hits)

    # Strong: single overwhelming hit OR multiple solid hits
    if best_sim >= _STRONG_SINGLE_HIT_SIM:
        return "strong"
    if n_hits >= _STRONG_MIN_HITS and avg_sim >= _STRONG_MIN_AVG_SIM:
        return "strong"

    # Weak: single borderline hit below the weak ceiling
    if n_hits <= _WEAK_MAX_HITS and best_sim < _WEAK_MAX_SIM:
        return "weak"

    # Everything else is moderate
    return "moderate"


def probe_collections(
    phrases: List[str],
    knowledge_bases: Dict[str, dict],
    session_id: str = "",
    top_k_per_phrase: int = 3,
) -> SemanticProbeResult:
    """
    Probe all configured knowledge base collections with extracted phrases.

    Args:
        phrases: Candidate phrases from extract_candidate_phrases()
        knowledge_bases: The KNOWLEDGE_BASES dict from gaia_constants.json
        session_id: For session-level caching
        top_k_per_phrase: Max results per phrase per collection

    Returns:
        SemanticProbeResult with hits, primary/supplemental collections, timing.
    """
    t0 = time.perf_counter()

    cache = _get_session_cache(session_id) if session_id else None
    if cache:
        cache.advance_turn()

    all_hits: List[ProbeHit] = []
    phrases_to_probe: List[str] = []
    from_cache_count = 0

    # Separate cached vs. new phrases
    for phrase in phrases:
        if cache:
            cached = cache.get(phrase)
            if cached is not None:
                all_hits.extend(cached)
                from_cache_count += 1
                continue
        phrases_to_probe.append(phrase)

    # Probe each collection with new phrases
    # Exclude domain-specific collections (e.g. D&D campaigns) from general
    # queries to prevent knowledge contamination. These should only be probed
    # when the user explicitly engages with that domain.
    _EXCLUDED_COLLECTIONS = frozenset({"dnd_campaign"})
    collection_names = [c for c in knowledge_bases.keys() if c not in _EXCLUDED_COLLECTIONS]
    if phrases_to_probe:
        # One batched embedding per phrase, reused by every collection
        # (was one encode per phrase per collection: ~4 s of a turn, rdq1.7).
        try:
            from gaia_common.utils.vector_indexer import warm_embeddings
            warm_embeddings(phrases_to_probe)
        except Exception:
            logger.debug("SemanticProbe: batch embedding failed; collections embed per phrase",
                         exc_info=True)
    for cname in collection_names:
        if not phrases_to_probe:
            break
        try:
            hits = _probe_single_collection(phrases_to_probe, cname, top_k_per_phrase)
            all_hits.extend(hits)

            # Cache results per phrase
            if cache:
                # Group hits by phrase for this collection
                phrase_hit_map: Dict[str, List[ProbeHit]] = {}
                for h in hits:
                    phrase_hit_map.setdefault(h.phrase, []).append(h)
                for phrase in phrases_to_probe:
                    cached_existing = cache.get(phrase)
                    new_hits = phrase_hit_map.get(phrase, [])
                    if cached_existing:
                        # Merge with any hits already cached from other collections
                        cache.put(phrase, cached_existing + new_hits)
                    else:
                        cache.put(phrase, new_hits)
        except Exception as e:
            logger.warning("SemanticProbe: collection '%s' probe failed: %s", cname, e)

    # Deduplicate hits (same phrase+collection+filename+chunk_idx)
    seen_keys = set()
    deduped: List[ProbeHit] = []
    for h in all_hits:
        key = (h.phrase.lower(), h.collection, h.filename, h.chunk_idx)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(h)

    # Sort by similarity descending
    deduped.sort(key=lambda h: h.similarity, reverse=True)

    primary, supplemental = _determine_primary_and_supplemental(deduped)

    strength = _classify_probe_strength(deduped, primary)
    if strength == "weak":
        # l0pf: a single borderline hit is noise, and nothing read the
        # strength: "thinking" in "I'm thinking of painting my front door"
        # met an AST dump of her code at 0.43, the turn took that knowledge
        # base, its chunks went in her prompt, and she said she'd ask Azrael
        # about the door. Set aside: no primary, no hits (the strength stays
        # in the metrics).
        logger.info("SemanticProbe: weak match set aside: %s",
                    [(h.phrase, h.collection, round(h.similarity, 3)) for h in deduped[:3]])
        deduped, primary, supplemental = [], None, []

    elapsed_ms = (time.perf_counter() - t0) * 1000

    result = SemanticProbeResult(
        hits=deduped,
        primary_collection=primary,
        supplemental_collections=supplemental,
        probe_time_ms=elapsed_ms,
        phrases_tested=phrases,
        from_cache=from_cache_count,
        probe_strength=strength,
    )

    logger.info(
        "SemanticProbe: %d phrases → %d hits across %d collections "
        "(primary=%s, strength=%s, supplemental=%s, cache=%d, %.1fms)",
        len(phrases), len(deduped), len(collection_names),
        primary, strength, supplemental, from_cache_count, elapsed_ms,
    )

    return result


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# CIL (Cognitive Index Layer) integration
# ---------------------------------------------------------------------------
_cil_cache: Optional[Dict] = None
_cil_cache_time: float = 0.0
_CIL_CACHE_TTL = 60.0  # Reload index every 60 seconds


def _load_cil_index() -> Dict[str, Dict]:
    """Load and parse gaia-index.md into a keyword → entry mapping.

    Returns dict of {keyword_lower: {"id": str, "path": str, "description": str}}
    """
    global _cil_cache, _cil_cache_time
    now = time.time()
    if _cil_cache is not None and (now - _cil_cache_time) < _CIL_CACHE_TTL:
        return _cil_cache

    from pathlib import Path
    index_path = Path("/shared/memory/gaia-index.md")
    if not index_path.exists():
        _cil_cache = {}
        _cil_cache_time = now
        return _cil_cache

    entries = {}
    try:
        text = index_path.read_text()
        # Parse [ID-XXX] entries with their -> pointers
        current_id = None
        current_desc = ""
        current_paths: List[str] = []

        for line in text.split("\n"):
            line = line.strip()
            # Match entry headers: [ID-001] description text
            id_match = re.match(r'\[([A-Z]+-\d+)\]\s+(.*)', line)
            if id_match:
                # Save previous entry
                if current_id and current_paths:
                    # Extract keywords from description
                    keywords = [w.lower() for w in current_desc.split()
                                if len(w) > 3 and w.lower() not in _COMMON_WORDS]
                    for kw in keywords:
                        entries[kw] = {
                            "id": current_id,
                            "description": current_desc,
                            "path": current_paths[0] if current_paths else "",
                            "all_paths": current_paths,
                        }
                current_id = id_match.group(1)
                current_desc = id_match.group(2)
                current_paths = []
            elif line.startswith("->"):
                path = line[2:].strip()
                current_paths.append(path)

        # Save last entry
        if current_id and current_paths:
            keywords = [w.lower() for w in current_desc.split()
                        if len(w) > 3 and w.lower() not in _COMMON_WORDS]
            for kw in keywords:
                entries[kw] = {
                    "id": current_id,
                    "description": current_desc,
                    "path": current_paths[0],
                    "all_paths": current_paths,
                }
    except Exception:
        logger.debug("CIL index parse failed", exc_info=True)

    _cil_cache = entries
    _cil_cache_time = now
    return entries


def _cil_lookup(phrases: List[str]) -> Dict[str, Dict]:
    """Check extracted phrases against the CIL index.

    Returns dict of {phrase: {"path": str, "snippet": str}} for matches.
    """
    index = _load_cil_index()
    if not index:
        return {}

    from pathlib import Path
    hits = {}
    for phrase in phrases:
        phrase_lower = phrase.lower()
        # Check each word in the phrase against index keywords
        for word in phrase_lower.split():
            if word in index:
                entry = index[word]
                # Try to fetch the topic file for a snippet
                topic_path = entry["path"]
                snippet = ""
                try:
                    p = Path(topic_path)
                    if p.exists():
                        content = p.read_text()
                        # Take first 500 chars after the header
                        lines = content.split("\n")
                        body = "\n".join(l for l in lines if not l.startswith("#"))[:500]
                        snippet = body.strip()
                except Exception:
                    pass

                hits[phrase] = {
                    "path": topic_path,
                    "snippet": snippet,
                    "index_id": entry["id"],
                    "description": entry["description"],
                }
                break  # One match per phrase is enough

    return hits


def _find_ungrounded_entities(
    phrases: List[str],
    cil_hits: Dict,
    probe_result,
) -> List[str]:
    """Find extracted entities that have no grounding from CIL or vector search.

    Only returns entities that look like specific concepts (capitalized,
    multi-word, or technical-looking) — not common conversational phrases.
    """
    grounded = set()

    # Entities grounded by CIL
    for phrase in (cil_hits or {}):
        grounded.add(phrase.lower())

    # Entities grounded by vector search (had hits)
    if probe_result and hasattr(probe_result, 'hits'):
        # rdq1.12: this read hit.matched_phrases, which ProbeHit never had:
        # from 2026-04-06 every probe that found a hit raised here, and
        # agent_core dropped the whole result (keywords decided instead).
        for hit in (probe_result.hits or []):
            grounded.add(hit.phrase.lower())
    # Also check primary/supplemental collections for any phrase matches
    if probe_result and hasattr(probe_result, 'phrases_tested'):
        tested = getattr(probe_result, 'phrases_tested', []) or []
        if probe_result.has_hits:
            # If probe found hits, all tested phrases are considered grounded
            for p in tested:
                grounded.add(p.lower())

    # GAIA commands and state names — these are NOT entities to web-search
    _GAIA_STOP_WORDS = {
        "focus", "focusing", "sleep", "sleeping", "wake", "waking",
        "awake", "dreaming", "drowsy", "active", "idle",
        "prime", "core", "nano", "oracle", "groq",
        "gaia", "execute", "tool", "tools", "search",
        "please", "recite", "tell", "explain", "describe",
        "help", "hello", "thanks", "thank",
    }

    ungrounded = []
    for phrase in phrases:
        if phrase.lower() in grounded:
            continue
        if phrase.lower() in _GAIA_STOP_WORDS:
            continue
        # People she knows are hers to describe, not the web's: "Azrael"
        # brought back pages about the angel, "Anton Snark" a stranger
        # (92g3, 2026-11-11). The prompt describes them from the registry.
        if _known_person(phrase):
            continue
        # Only include entity-like phrases:
        # - Capitalized (proper noun)
        # - Multi-word
        # - Contains numbers (version-like)
        # - 5+ chars (not just "the", "how")
        if len(phrase) < 5:
            continue
        is_entity = (
            phrase[0].isupper() or  # Starts with capital
            " " in phrase or         # Multi-word
            any(c.isdigit() for c in phrase)  # Contains numbers
        )
        if is_entity:
            ungrounded.append(phrase)

    return ungrounded[:3]  # Cap at 3 to limit latency


def _known_person(phrase: str) -> bool:
    """Whether a phrase is the name of someone in her people registry."""
    try:
        from gaia_common.utils.people import PeopleRegistry
        registry = PeopleRegistry()
        words = phrase.split()
        return any(registry.find_by_name(n) for n in {phrase, words[-1] if words else ""} if n)
    except Exception:
        return False


def _web_search_fallback(entities: List[str], session_id: str = "") -> Dict[str, Dict]:
    """Lightweight web search for ungrounded entities.

    Calls gaia-mcp web_search for each entity, returns top result titles
    and snippets as grounding candidates. Timeout is aggressive (5s per query)
    to avoid blocking the inference pipeline.

    Returns: {entity: {"results": [...], "source": "web_search"}}
    """
    import json as _json
    from urllib.request import Request, urlopen

    # 8wom: a drill's lookups mark nothing and aren't remembered; who asked
    # goes with them (these calls skip mcp_client).
    from gaia_core.utils.mcp_client import turn_params
    from urllib.error import URLError

    MCP_ENDPOINT = "http://gaia-mcp:8765/jsonrpc"
    results = {}

    # 76hb: which remembered hits may stand in for this entity's search.
    # A record retrieved FOR this entity (question_match) is a cached copy
    # of that very search; one confirmed by an earlier answer proved useful.
    # Others — e.g. pages kept for "Where did King Arthur get Excalibur?",
    # recalled for the entity "Excalibur" — are a different search's results
    # and only fill in when the web returns nothing. Records that failed
    # this query before (unhelpful_match) never stand in. Same thresholds
    # as knowledge_router (6afh).
    _MATCH = 0.6

    def _stands_in(h: Dict) -> bool:
        return (float(h.get("unhelpful_match") or 0.0) < _MATCH
                and (float(h.get("question_match") or 0.0) >= _MATCH
                     or bool(h.get("times_confirmed"))))

    def _recall(entity: str) -> Tuple[List[Dict], List[Dict]]:
        """0vuz: what she looked up before about this entity, split into
        (hits that can replace the search, hits that are only a fallback).
        The hits keep their provenance so the prompt can cite them."""
        try:
            payload = _json.dumps({
                "jsonrpc": "2.0",
                "method": "palace_recall_lookup",
                "params": turn_params({"query": entity, "top_k": 3, "min_score": 0.6}, session_id),
                "id": 1,
            }).encode()
            req = Request(MCP_ENDPOINT, data=payload,
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=2) as resp:
                data = _json.loads(resp.read())
            hits = [h for h in (data.get("result") or {}).get("results", [])
                    if isinstance(h, dict) and h.get("snippet") and not h.get("stale")]
        except Exception:
            logger.debug("Lookup memory recall failed for '%s'", entity, exc_info=True)
            return [], []

        def _fmt(h: Dict) -> Dict:
            return {
                "title": h.get("title") or h.get("domain", ""),
                "snippet": (h.get("snippet") or "")[:200],
                "url": h.get("url", ""),
                "remembered": True,
                "retrieved_at": h.get("retrieved_at", ""),
                "stale": False,
            }
        strong = [_fmt(h) for h in hits if _stands_in(h)]
        weak = [_fmt(h) for h in hits if not _stands_in(h)]
        return strong, weak

    for entity in entities:
        remembered, fallback = _recall(entity)
        if remembered:
            results[entity] = {"results": remembered, "source": "lookup_memory", "query": entity}
            logger.info("Web fallback for '%s': answered from %d remembered lookup(s), no search",
                        entity, len(remembered))
            continue
        if fallback:
            logger.info("Web fallback for '%s': %d remembered lookup(s) were for other questions; searching",
                        entity, len(fallback))
        try:
            payload = _json.dumps({
                "jsonrpc": "2.0",
                "method": "web_search",
                "params": turn_params({"query": entity, "max_results": 3}, session_id),
                "id": 1,
            }).encode()
            req = Request(MCP_ENDPOINT, data=payload,
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=5) as resp:
                data = _json.loads(resp.read())

            search_result = data.get("result", data)
            if isinstance(search_result, list):
                search_result = search_result[0] if search_result else {}

            web_hits = search_result.get("results", [])
            if web_hits:
                # Summarize top results as title + snippet
                candidates = []
                for hit in web_hits[:3]:
                    candidates.append({
                        "title": hit.get("title", ""),
                        "snippet": hit.get("body", hit.get("snippet", ""))[:200],
                        "url": hit.get("href", hit.get("url", "")),
                    })
                results[entity] = {
                    "results": candidates,
                    "source": "web_search",
                    "query": entity,
                }
                logger.debug("Web fallback for '%s': %d results", entity, len(candidates))
        except (URLError, TimeoutError):
            logger.debug("Web fallback timed out for '%s'", entity)
        except Exception:
            logger.debug("Web fallback failed for '%s'", entity, exc_info=True)
        if entity not in results and fallback:
            # The web gave nothing (empty, down, or over budget): what she
            # looked up for other questions still beats no context.
            results[entity] = {"results": fallback, "source": "lookup_memory", "query": entity}
            logger.info("Web fallback for '%s': search empty; using %d remembered lookup(s) instead",
                        entity, len(fallback))

    return results


def should_skip_probe(user_input: str) -> bool:
    """Check short-circuit rules: skip probe for trivial inputs."""
    stripped = (user_input or "").strip()

    # Empty or reflex command
    if stripped.lower() in _REFLEX_COMMANDS:
        return True

    # Too short to be meaningful
    word_count = len(stripped.split())
    if word_count < _MIN_WORDS:
        return True

    return False


def run_semantic_probe(
    user_input: str,
    knowledge_bases: Dict[str, dict],
    session_id: str = "",
    top_k_per_phrase: int = _PROBE_CFG.get("top_k_per_phrase", 3),
    own_names=(),
) -> SemanticProbeResult:
    """
    Top-level entry point: extract phrases, probe collections, return results.

    Call this from agent_core.run_turn() before persona selection and intent
    detection. Wire the result into the CognitionPacket as a DataField.

    Args:
        user_input: Raw user message
        knowledge_bases: KNOWLEDGE_BASES dict from config/constants
        session_id: Session identifier for caching
        top_k_per_phrase: Max results per phrase per collection

    Returns:
        SemanticProbeResult (may be empty if short-circuited or no hits)
    """
    stats = _get_session_stats(session_id) if session_id else None

    # Phrases from the person's own words: a pasted dev journal had its quoted
    # lines ("X is a friend of mine named Y") looked up on the web (5qv4).
    user_input = asking_text(user_input)
    if should_skip_probe(user_input):
        logger.debug("SemanticProbe: skipped (short-circuit)")
        result = SemanticProbeResult()
        if stats:
            stats.record(result, was_skipped=True)
        return result

    phrases = extract_candidate_phrases(user_input)
    if not phrases:
        logger.debug("SemanticProbe: no interesting phrases extracted")
        result = SemanticProbeResult(phrases_tested=[])
        if stats:
            stats.record(result)
        return result

    logger.info("SemanticProbe: extracted %d phrases: %s", len(phrases), phrases)

    # CIL lookup: check extracted phrases against the Cognitive Index Layer.
    # If an entity matches an index entry, fetch the topic file directly
    # instead of relying on vector similarity. This gives precise grounding.
    cil_hits = _cil_lookup(phrases)
    if cil_hits:
        logger.info("SemanticProbe: CIL matched %d phrases → %s",
                     len(cil_hits), list(cil_hits.keys()))

    result = probe_collections(
        phrases=phrases,
        knowledge_bases=knowledge_bases,
        session_id=session_id,
        top_k_per_phrase=top_k_per_phrase,
    )

    # Inject CIL topic file content into result as supplemental context
    if cil_hits:
        for phrase, topic_info in cil_hits.items():
            topic_path = topic_info.get("path")
            topic_snippet = topic_info.get("snippet", "")
            if topic_snippet:
                if result.cil_grounding is None:
                    result.cil_grounding = {}
                result.cil_grounding[phrase] = {
                    "path": topic_path,
                    "snippet": topic_snippet,
                    "source": "cognitive_index",
                }

    # Web search fallback: for entities that have NO grounding (no CIL match,
    # no vector hits), trigger a lightweight web search to surface candidates.
    # Only fires for proper-noun-like phrases that look like specific concepts.
    ungrounded = _find_ungrounded_entities(phrases, cil_hits, result)
    # Names the person made up in this conversation ("the nation is called
    # Brennmark") aren't on the web; searching found other things by that name.
    if ungrounded and own_names:
        from gaia_core.cognition.nlu.intent_detection import is_own_name
        _theirs = [e for e in ungrounded if is_own_name(e, own_names)]
        if _theirs:
            logger.info("SemanticProbe: not searching the web for their own names: %s", _theirs)
            ungrounded = [e for e in ungrounded if e not in _theirs]
    # 2026-12-02: names in a turn that stays home (thanks, plans, campaign
    # notes, a question about her) don't go to a search engine either.
    if ungrounded:
        try:
            from gaia_core.cognition.nlu.intent_detection import web_unwarranted
            _why = web_unwarranted(user_input or "")
            if _why:
                logger.info("SemanticProbe: not searching the web (%s): %s", _why, ungrounded)
                ungrounded = []
        except Exception:
            logger.debug("SemanticProbe: web gate failed", exc_info=True)
    if ungrounded:
        web_results = _web_search_fallback(ungrounded, session_id)
        if web_results:
            if result.web_grounding is None:
                result.web_grounding = {}
            result.web_grounding.update(web_results)
            logger.info("SemanticProbe: web fallback grounded %d entities: %s",
                         len(web_results), list(web_results.keys()))

    if stats:
        stats.record(result)
        if stats.total_probes % 10 == 0:
            logger.info(
                "SemanticProbe session stats [%s]: %d probes, hit_rate=%.0f%%, "
                "avg_time=%.1fms, cache_hits=%d",
                session_id[:8] if session_id else "?",
                stats.total_probes, stats.hit_rate * 100,
                stats.avg_probe_time_ms, stats.total_cache_hits,
            )

    return result
