"""
MemPalace — Structured Memory Architecture for GAIA.

Orchestrates the full memory pipeline:
  general_extractor (classify) → AAAK dialect (compress) → KG (entities) → disk (persist)

The palace is organized spatially:
  Palace → Wings → Rooms → Memories (AAAK files)

Each memory flows through:
  1. Classification via general_extractor → memory_type
  2. Routing via type_to_room config → wing/room
  3. Compression via AAAK dialect → symbolic form
  4. Persistence to wing/room directory on disk
  5. Entity extraction → KG triples

Usage:
    from gaia_common.utils.mempalace import MemPalace
    from gaia_common.config import Config

    config = Config()
    palace = MemPalace(config.constants.get("MEMPALACE", {}))
    result = palace.store("We decided to use NF4 quantization for Core.", source="conversation")
    results = palace.recall("quantization")
    layout = palace.navigate()
    stats = palace.status()

Lifecycle (6afh): memories in permanent wings/rooms (config
MEMPALACE.lifecycle.permanent, default identity + operational/milestones)
or pinned by id (<root>/pinned.json) are kept forever. sweep() moves the
rest, once unused for lifecycle.archive_after_days, to <root>/archive/<wing>/<room>/
— still searchable with recall(include_archive=True), but not in everyday
recall. Recall hits count as use (their mtime is refreshed). The lookup
memory has its own, finer-grained lifecycle (LookupMemory.sweep), run too.
"""

import difflib
import hashlib
import json
import logging
import os
import re
import shutil
import time
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from gaia_common.utils.aaak_dialect import AAKDialect
from gaia_common.utils.general_extractor import extract_memories
from gaia_common.utils.knowledge_graph import KnowledgeGraph
from gaia_common.utils.lookup_memory import LookupMemory, compact_lookup
from gaia_common.utils.palace_library import DEFAULT_SYNC_INTERVAL, PalaceLibrary
from gaia_common.utils.work_memory import WorkMemory, compact_work

logger = logging.getLogger("GAIA.MemPalace")

# Kept forever unless config says otherwise: who she is, and what she's done.
DEFAULT_PERMANENT = ("identity", "operational/milestones")
DEFAULT_ARCHIVE_AFTER_DAYS = 365
ARCHIVE_DIRNAME = "archive"
RESTRICTED = "restricted"
RESTRICTED_NOTE = ("This part of the palace is restricted: it isn't opened on request. "
                   "It holds things kept private for safety.")


def _room_desc(room_def) -> str:
    """A room is configured as a description, or a dict with one."""
    return room_def.get("description", "") if isinstance(room_def, dict) else str(room_def or "")


def _closest(name: str, options: List[str]) -> Optional[str]:
    """'operations' -> 'operational', 'blueprint' -> 'blueprints': one
    clear near-miss of a name, else None."""
    by_norm = {_norm_name(o): o for o in options}
    pref = [o for n, o in by_norm.items() if len(name) >= 4 and (n.startswith(name[:6]) or name.startswith(n))]
    if len(pref) == 1:
        return pref[0]
    close = difflib.get_close_matches(name, list(by_norm), n=2, cutoff=0.75)
    return by_norm[close[0]] if len(close) == 1 else None


_PROVENANCE_PREFIX = "#stored_by "


def provenance_line(stored_by: dict) -> str:
    """The line recording who asked for a memory to be kept."""
    return _PROVENANCE_PREFIX + json.dumps({"who": str(stored_by.get("who") or "someone"),
                                            "id": str(stored_by.get("id") or ""),
                                            "operator": bool(stored_by.get("operator"))},
                                           ensure_ascii=False)


def split_provenance(content: str) -> tuple:
    """(content without its provenance line, who stored it or None)."""
    head, sep, last = (content or "").rpartition("\n")
    line = last if sep else content or ""
    if not line.startswith(_PROVENANCE_PREFIX):
        return content, None
    try:
        who = json.loads(line[len(_PROVENANCE_PREFIX):])
    except ValueError:
        return content, None
    return (head if sep else ""), (who if isinstance(who, dict) else None)


def _norm_name(name) -> str:
    """'Operational Wing' -> 'operational'; 'Core Principles' -> 'core_principles'."""
    s = str(name or "").strip().lower()
    s = re.sub(r"^(?:the|my|your)\s+", "", s)
    s = re.sub(r"\s+(?:wing|room|shelf)$", "", s)
    return re.sub(r"[\s\-]+", "_", s)


def _names_someone_else(hit: dict, asker: str) -> bool:
    """751u: a told fact naming a person she knows is that person's, for
    Azrael, the person and whoever told it; not for anyone else."""
    if not hit.get("told_by"):
        return False
    tellers = {t.get("id") for t in hit.get("told_by") or [] if isinstance(t, dict)}
    if asker and asker in tellers:
        return False
    try:
        from gaia_common.utils.people import PeopleRegistry, person_for_teller
        me = (person_for_teller(asker) or {}).get("id") if asker else None
        text = str(hit.get("snippet") or "").lower()   # the title is "Told by <teller>"
        for person in PeopleRegistry().everyone():
            if person.get("id") == me:
                continue
            if any(re.search(rf"\b{re.escape(n.lower())}\b", text) for n in person.get("names", []) if n):
                return True
    except Exception:
        return True   # unsure whose it is: kept back
    return False


class MemPalace:
    """Structured memory palace for GAIA — spatial memory with compression and KG."""

    def __init__(self, config: dict):
        """Initialize from MEMPALACE section of gaia_constants.

        Args:
            config: The MEMPALACE dict from gaia_constants.json.
        """
        self._config = config
        self._root_dir = Path(config.get("root_dir", "/knowledge/mempalace"))
        self._wings = config.get("wings", {})
        self._type_to_room = config.get("type_to_room", {})
        self._entities = config.get("entities", {})

        # Initialize sub-components
        kg_path = config.get("kg_path")
        self._kg = KnowledgeGraph(db_path=kg_path)
        self._dialect = AAKDialect(entities=self._entities)
        # 0vuz: what she has looked up, verbatim + provenance (the AAAK
        # wings keep only compressed codes, which can't answer a question).
        self.lookups = LookupMemory(self._root_dir / "knowledge" / "lookups")
        # yx93: whole texts she knows by heart, word for word.
        self.works = WorkMemory(self._root_dir / "knowledge" / "works")
        lifecycle = config.get("lifecycle", {}) or {}
        self._permanent = tuple(lifecycle.get("permanent", DEFAULT_PERMANENT))
        self._archive_after_days = float(lifecycle.get("archive_after_days", DEFAULT_ARCHIVE_AFTER_DAYS))
        self._archive_dir = self._root_dir / ARCHIVE_DIRNAME
        self._pins_path = self._root_dir / "pinned.json"
        # zbwe: reference shelves synced from their sources (blueprints,
        # tools, contracts, core documents), read with read().
        self.library = PalaceLibrary(
            self._root_dir, self._wings, config.get("sync_sources", {}),
            interval=float(config.get("sync_interval_seconds", DEFAULT_SYNC_INTERVAL)))

        # Create palace directory structure
        self._ensure_directories()

        # Seed KG if empty
        try:
            stats = self._kg.stats()
            if stats.get("entities", 0) == 0:
                from gaia_common.config import Config
                constants = Config().constants
                self._kg.seed_from_gaia_constants(constants)
                logger.info("KG seeded from constants on first palace init")
        except Exception as e:
            logger.warning("Could not seed KG: %s", e)

        logger.info(
            "MemPalace initialized: root=%s, wings=%d, rooms=%d",
            self._root_dir,
            len(self._wings),
            sum(len(w.get("rooms", {})) for w in self._wings.values()),
        )

    def _ensure_directories(self):
        """Create wing/room directories if they don't exist."""
        self._root_dir.mkdir(parents=True, exist_ok=True)
        for wing_name, wing_def in self._wings.items():
            wing_dir = self._root_dir / wing_name
            wing_dir.mkdir(exist_ok=True)
            for room_name in wing_def.get("rooms", {}):
                (wing_dir / room_name).mkdir(exist_ok=True)

    # ── Names and access (zbwe) ──────────────────────────────────────────

    def resolve_wing(self, wing) -> Optional[str]:
        if not wing:
            return None
        if wing in self._wings:
            return wing
        n = _norm_name(wing)
        exact = next((w for w in self._wings if _norm_name(w) == n), None)
        return exact or _closest(n, list(self._wings))

    def resolve_room(self, wing: str, room) -> Optional[str]:
        rooms = self._wings.get(wing, {}).get("rooms", {})
        if not room:
            return None
        if room in rooms:
            return room
        n = _norm_name(room)
        exact = next((r for r in rooms if _norm_name(r) == n), None)
        return exact or _closest(n, list(rooms))

    def is_restricted(self, wing: str, room: str = None) -> bool:
        """A wing or room marked access: restricted is never opened on a
        request; only internal processes (include_restricted=True,
        in-process) see inside."""
        wdef = self._wings.get(wing, {})
        if wdef.get("access") == RESTRICTED:
            return True
        if room:
            rdef = wdef.get("rooms", {}).get(room)
            return isinstance(rdef, dict) and rdef.get("access") == RESTRICTED
        return False

    def _restricted_rel(self, rel: Path) -> bool:
        parts = rel.parts
        return bool(parts) and self.is_restricted(parts[0], parts[1] if len(parts) > 2 else None)

    def _open_synced_rooms(self, include_restricted: bool = False) -> List[str]:
        return [k for k in self.library.synced_rooms()
                if include_restricted or not self.is_restricted(*k.split("/", 1))]

    def read(self, doc: str = "", wing: str = None, room: str = None, part: int = 1,
             include_restricted: bool = False) -> dict:
        """Read a document from a synced shelf, in parts. Wing/room narrow
        the search; a doc name alone is looked for on every open shelf."""
        try:
            self.library.maybe_sync()
        except Exception as e:
            logger.warning("MemPalace: library sync failed: %s", e)
        rooms = self._open_synced_rooms(include_restricted)
        if room and not wing:
            owners = [w for w in self._wings if self.resolve_room(w, room)]
            wing = owners[0] if len(owners) == 1 else None
        if not str(doc or "").strip():
            # zbwe: "what's on your library shelves?" came as read(wing=library)
            # with no document; show what's there to read.
            out = self.navigate(wing=wing or "library", room=room, include_restricted=include_restricted)
            if out.get("ok"):
                out["note"] = "No document named; here is what is on the shelf. Open one with read(doc=...)."
            return out
        if wing:
            w = self.resolve_wing(wing)
            if not w:
                return {"ok": False, "error": f"Wing '{wing}' not found", "wings": list(self._wings)}
            if self.is_restricted(w) and not include_restricted:
                return {"ok": False, "restricted": True, "error": RESTRICTED_NOTE}
            r = self.resolve_room(w, room) if room else None
            if room and not r:
                return {"ok": False, "error": f"Room '{room}' not found in wing '{w}'",
                        "rooms": list(self._wings[w].get("rooms", {}))}
            if r and self.is_restricted(w, r) and not include_restricted:
                return {"ok": False, "restricted": True, "error": RESTRICTED_NOTE}
            rooms = [k for k in rooms if k == f"{w}/{r}" or (not r and k.startswith(f"{w}/"))]
            if not rooms:
                return {"ok": False, "error": f"{w}{'/' + r if r else ''} holds memories, not documents: "
                        "use navigate to list them or recall to search them."}
        found = self.library.find_doc(doc, rooms)
        if not found["ok"]:
            return found
        return self.library.read(found["room"], found["doc"], part=part)

    # ── Store ────────────────────────────────────────────────────────────

    def store(self, text: str, source: str = "unknown", date_str: str = None,
              stored_by: Optional[dict] = None) -> dict:
        """Store a memory through the full pipeline.

        1. Classify via general_extractor -> memory_type
        2. Map memory_type -> wing/room via type_to_room config
        3. Compress via AAAK dialect -> symbolic form
        4. Write AAAK file to wing/room directory on disk
        5. Extract basic entities and add to KG
        6. Return {palace_id, wing, room, compressed_size, raw_size}
        """
        if not text or not text.strip():
            return {"ok": False, "error": "Empty text"}

        date_str = date_str or date.today().isoformat()

        # 1. Classify
        memories = extract_memories(text)
        if not memories:
            # If extractor finds nothing, default to technical
            memory_type = "technical"
        else:
            # Use the type of the first (highest-confidence) memory
            memory_type = memories[0].get("memory_type", "technical")

        # 2. Route to wing/room
        room_path = self._type_to_room.get(memory_type, "operational/preferences")
        parts = room_path.split("/", 1)
        wing = parts[0]
        room = parts[1] if len(parts) > 1 else "misc"

        # Validate wing/room exist in config, fallback if not
        if wing not in self._wings:
            wing = "operational"
        if room not in self._wings.get(wing, {}).get("rooms", {}):
            # Use first room in wing as fallback
            rooms = list(self._wings.get(wing, {}).get("rooms", {}).keys())
            room = rooms[0] if rooms else "misc"

        # 3. Compress via AAAK
        metadata = {
            "source": source,
            "wing": wing,
            "room": room,
            "date": date_str,
        }
        compressed = self._dialect.compress(text, metadata=metadata)
        # Who asked for it to be kept (gaia-mcp's _stored_by): the last line,
        # so the first line stays the memory's title.
        if isinstance(stored_by, dict):
            compressed += "\n" + provenance_line(stored_by)

        # 4. Write to disk
        palace_id = self._generate_id(text, date_str)
        room_dir = self._root_dir / wing / room
        room_dir.mkdir(parents=True, exist_ok=True)
        file_path = room_dir / f"{palace_id}.aaak"
        file_path.write_text(compressed, encoding="utf-8")

        # 5. Extract entities and add to KG
        triples_added = self._extract_and_store_triples(
            text, memory_type, wing, room, source, date_str, palace_id
        )

        raw_size = len(text.encode("utf-8"))
        compressed_size = len(compressed.encode("utf-8"))
        stats = self._dialect.compression_stats(text, compressed)

        logger.info(
            "Stored memory: %s/%s/%s (type=%s, ratio=%sx, triples=%d)",
            wing, room, palace_id, memory_type, stats["ratio"], triples_added,
        )

        return {
            "ok": True,
            "palace_id": palace_id,
            "wing": wing,
            "room": room,
            "memory_type": memory_type,
            "raw_size": raw_size,
            "compressed_size": compressed_size,
            "compression_ratio": stats["ratio"],
            "triples_added": triples_added,
        }

    def _generate_id(self, text: str, date_str: str) -> str:
        """Generate a deterministic but unique palace ID."""
        content_hash = hashlib.md5(
            f"{text}{date_str}{datetime.now().isoformat()}".encode()
        ).hexdigest()[:10]
        return f"{date_str}_{content_hash}"

    def _extract_and_store_triples(
        self,
        text: str,
        memory_type: str,
        wing: str,
        room: str,
        source: str,
        date_str: str,
        palace_id: str,
    ) -> int:
        """Extract entities from text and add basic KG triples.

        World Model Stage 0 (hrp) — rewrote the entity-detection path
        to stop polluting the KG with token-fragment 'entities' like
        'sup', 'bow', 'new' (truncated 3-char codes from AAAK's
        compression layer). AAAK codes are useful for symbolic
        compression but they are NOT entity names; storing them as KG
        subjects degrades every downstream query.

        New approach:
        - Use proper named-entity extraction (multi-word Title Case
          spans, 4+ char ALL-CAPS acronyms) instead of AAAK codes
        - Stopword filtering rejects sentence-openers ('Between',
          'Speaking', possessive pronouns, etc.)
        - Minimum length 5 chars for single-word entities (raised
          from 2 — the old threshold accepted 'SUP', 'BOW')
        - Drop topic-based 'related_to' triples entirely. Topics are
          frequency-ranked common nouns; they make terrible KG entities.
          (Real topical relationships should come from semantic
          inference, not bag-of-words frequency.)
        - Confidence reflects extraction certainty: 1.0 for known-
          registry matches, 0.7 for fallback-detected names.
        """
        count = 0
        try:
            # Don't store palace_id triples — palace_id is a synthetic
            # opaque ID, not a real entity. Keep palace<->location
            # mapping in the AAAK files themselves, not in the KG.
            # (Removed: stored_in and memory_type triples.)

            entities = self._extract_kg_entities(text)
            seen_subjects: set = set()
            for entity_name, confidence in entities[:5]:
                # Dedupe per-text
                key = entity_name.lower()
                if key in seen_subjects:
                    continue
                seen_subjects.add(key)

                self._kg.add_triple(
                    entity_name, "mentioned_in", palace_id,
                    valid_from=date_str, source=source,
                    confidence=confidence,
                )
                count += 1

        except Exception as e:
            logger.warning("KG triple extraction failed: %s", e)

        return count

    # Stopwords for fallback entity detection — pronouns, sentence-
    # openers, common acronyms that shouldn't be KG entities.
    _ENTITY_STOPWORDS: "frozenset[str]" = frozenset({
        "The", "This", "That", "These", "Those", "Their", "There", "Then",
        "When", "Where", "What", "Which", "Who", "Whom", "Whose", "Why", "How",
        "His", "Her", "Its", "Our", "Your", "My",
        "He", "She", "It", "We", "You", "I", "They",
        "And", "But", "Or", "If", "So", "Also", "Just", "Only", "Both", "Each",
        "Some", "Most", "Many", "Any", "All", "None", "Every", "Other",
        "Such", "Same", "Said", "Note", "Yes", "No", "OK", "Okay",
        "Between", "Among", "Within", "Without", "Through", "Across",
        "Above", "Below", "Beyond", "After", "Before", "During", "Since",
        "Until", "While", "Although", "Though", "However", "Therefore",
        "Indeed", "Sorry", "Thanks", "Maybe", "Perhaps", "Often", "Always",
        "Never", "Sometimes", "Usually", "Likely", "Possibly", "Actually",
        "Especially", "Generally", "Specifically", "Currently",
        "Speaking", "Considering", "Beyond", "Regarding", "Concerning",
        "Including", "Excluding", "Apart", "Aside", "Otherwise",
        "Let", "Make", "Take", "Give", "Find", "Look", "Show", "Tell",
        "Have", "Has", "Had", "Will", "Would", "Could", "Should", "Might",
        "Must", "Need", "Want", "Like", "Love", "Hate", "Feel", "Think",
        "Believe", "Know", "Understand", "Remember", "Forget", "Imagine",
        # NOTE: system identifiers (GAIA, Prime, Core, Nano, AI, Azrael)
        # are NOT in this list — they are legitimate KG entities for
        # mempalace extraction. The consistency_detector has a similar
        # stopword list where these ARE filtered (to prevent self-
        # references from being flagged as confabulation), but that's
        # the opposite goal.
        "User", "Message",
        "API", "URL", "PDT", "UTC", "JSON", "HTTP", "HTTPS", "MCP",
        "GPU", "CPU", "RAM", "PST", "CST", "EST", "TLS", "SSL", "TCP", "UDP",
    })

    def _extract_kg_entities(self, text: str) -> List[Tuple[str, float]]:
        """Extract candidate entities suitable as KG subjects.

        Returns list of (name, confidence) tuples. Two passes:
          1. Known-registry match — high confidence (1.0)
          2. Multi-word Title Case + long acronym fallback — moderate
             confidence (0.7), gated by stopwords and minimum length

        Single Title Case words are NOT accepted. They produce too
        much noise from sentence-initial capitalizations ('Stoic',
        'Roman', 'Egyptian') that are common-knowledge concepts
        rather than discrete named entities.
        """
        if not text or len(text) < 5:
            return []

        out: List[Tuple[str, float]] = []
        seen: "set[str]" = set()

        # Pass 1: known entities from the AAAK registry. These are
        # canonical names the system has explicitly curated.
        for name in self._entities.keys():
            if not name or name.islower():
                continue  # skip lowercase registry codes
            if name.lower() in text.lower():
                key = name.lower()
                if key not in seen:
                    seen.add(key)
                    out.append((name, 1.0))

        # Pass 2: fallback extraction — multi-word Title Case spans.
        # Bounded by sentence to avoid matching "Oregon. Current".
        sentence_split = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
        multi_title = re.compile(
            r"\b(?:[A-Z][a-zA-Z]{1,}\.?\s+){1,3}[A-Z][a-zA-Z]{1,}\b"
        )
        for sent in sentence_split.split(text):
            for m in multi_title.finditer(sent):
                surface = m.group(0).strip().rstrip(".")
                if len(surface) < 5:
                    continue
                first = surface.split(None, 1)[0]
                if first in self._ENTITY_STOPWORDS:
                    # Drop sentence-opener; if remainder is still
                    # multi-word, try that.
                    remainder = surface.split(None, 1)[1] if " " in surface else ""
                    if remainder and " " in remainder and len(remainder) >= 5:
                        surface = remainder
                    else:
                        continue
                key = surface.lower()
                if key not in seen:
                    seen.add(key)
                    out.append((surface, 0.7))

        # Pass 3: 4+ char ALL-CAPS acronyms (skip stopword set).
        acronym = re.compile(r"\b[A-Z]{4,}(?:[-_][A-Z0-9]+)?\b")
        for m in acronym.finditer(text):
            surface = m.group(0)
            if surface in self._ENTITY_STOPWORDS:
                continue
            key = surface.lower()
            if key not in seen:
                seen.add(key)
                out.append((surface, 0.7))

        return out

    def _reverse_entity(self, code: str) -> Optional[str]:
        """Reverse-lookup: entity code -> entity name.

        Retained for backwards compatibility with callers that still use
        AAAK codes. Returns None for unknown codes rather than passing
        them through (the old "return code if len(code) >= 2" behavior
        is what produced the 'SUP'/'BOW'/'NEW' KG pollution).
        """
        for name, c in self._entities.items():
            if c == code:
                return name
        return None

    # ── Recall ───────────────────────────────────────────────────────────

    def recall(self, query: str, top_k: int = 5, include_archive: bool = False,
               include_lookups: bool = True, asker: str = "",
               include_conversations: bool = False, include_library: bool = False,
               include_restricted: bool = False, touch: bool = True, asker_operator: bool = False) -> dict:
        """Semantic recall with KG enrichment.
        touch=False (a drill, 8wom): nothing is marked as used, so a drill's
        recall doesn't keep an entry from the sweep.

        1. Search stored memories for query matches (text search across AAAK
           files; the archive only with include_archive)
        2. For any entities found in results, query KG for related triples
        3. Return {results: [...], kg_context: [...]}
        """
        if not query or not query.strip():
            return {"ok": False, "error": "Empty query"}

        query_lower = query.lower()
        query_words = set(re.findall(r"\b\w{3,}\b", query_lower))
        results = []

        # Search across all AAAK files
        for aaak_file in self._root_dir.rglob("*.aaak"):
            archived = self._is_archived(aaak_file)
            if archived and not include_archive:
                continue
            try:
                if not include_restricted and self._restricted_rel(aaak_file.relative_to(
                        self._archive_dir if archived else self._root_dir)):
                    continue
                content = aaak_file.read_text(encoding="utf-8")
                content_lower = content.lower()

                # Score by word overlap
                score = 0
                for word in query_words:
                    if word in content_lower:
                        score += 1

                if score > 0:
                    # Extract relative path for location
                    rel_path = aaak_file.relative_to(self._archive_dir if archived else self._root_dir)
                    parts = rel_path.parts
                    wing = parts[0] if len(parts) > 1 else "unknown"
                    room = parts[1] if len(parts) > 2 else "unknown"

                    body, stored_by = split_provenance(content)
                    results.append({
                        "palace_id": aaak_file.stem,
                        "wing": wing,
                        "room": room,
                        "content": body,
                        **({"stored_by": stored_by} if stored_by else {}),
                        "score": score,
                        "archived": archived,
                        "_path": aaak_file,
                    })
            except Exception:
                continue

        # Sort by score descending, take top_k
        results.sort(key=lambda x: -x["score"])
        results = results[:top_k]
        for r in results:
            # Being recalled is being used: keeps it out of the next sweep.
            _path = r.pop("_path")
            if not touch:
                continue
            try:
                os.utime(_path)
            except OSError:
                logger.debug("MemPalace: could not mark %s as used", r["palace_id"])

        # KG enrichment: query entities found in results
        kg_context = []
        seen_entities = set()
        for r in results:
            content = r.get("content", "")
            detected = self._dialect._detect_entities(content)
            for code in detected[:3]:
                entity_name = self._reverse_entity(code)
                if entity_name and entity_name not in seen_entities:
                    seen_entities.add(entity_name)
                    try:
                        facts = self._kg.query_entity(entity_name)
                        for fact in facts[:5]:
                            kg_context.append(fact)
                    except Exception:
                        pass

        # prip: what she has looked up is memory too, and the part that
        # holds facts (AAAK results are compressed codes). Recalling the
        # palace rummages both, with where each lookup came from.
        # (Internal callers that recall lookups themselves pass
        # include_lookups=False, so one question isn't counted twice.)
        try:
            lookups = [compact_lookup(h) for h in self.lookups.recall(
                query, top_k=top_k, include_archive=include_archive, asker=asker,
                touch=touch) if asker_operator or not _names_someone_else(h, asker)] if include_lookups else []
        except Exception as e:
            logger.warning("MemPalace: lookup recall failed for %r: %s", query[:80], e)
            lookups = []

        try:
            # The query may be a whole request naming the work in passing.
            work = self.works.recall(query) or self.works.mentioned(query)
        except Exception as e:
            logger.warning("MemPalace: work recall failed for %r: %s", query[:80], e)
            work = None

        # Works and lookups first: they hold the words and facts, and a
        # truncated tool result (what the model sees) should cut the AAAK
        # codes, not them.
        # 02m5: asked of her by name (the palace tool), what was said to her
        # counts too. Off for internal callers: a record of what was said is
        # not evidence of what is true (8xr4.19).
        conversations = []
        if include_conversations:
            try:
                from gaia_common.utils.conversation_memory import ConversationMemory, channel_of
                # 751u: what someone said to her is theirs. Azrael (the
                # operator) may recall any conversation; anyone else only
                # their own, and an unknown asker none.
                _cm = ConversationMemory(self._root_dir / "conversations")
                _only = None if asker_operator else _cm.sessions_of(asker)
                conversations = [] if _only == set() else [
                    {"where": channel_of(h.get("session_id", "")), "when": (h.get("ts") or "")[:10],
                     "they_said": (h.get("user") or "")[:300], "you_replied": (h.get("reply") or "")[:300]}
                    for h in _cm.recall_elsewhere("", query, top_k=3, only=_only)]
            except Exception as e:
                logger.warning("MemPalace: conversation recall failed for %r: %s", query[:80], e)

        # zbwe: asked of her by name, her reference shelves count too —
        # an excerpt and how to read the whole document.
        library = []
        if include_library:
            try:
                self.library.maybe_sync()
                library = self.library.search(query, self._open_synced_rooms(include_restricted), top_k=3)
            except Exception as e:
                logger.warning("MemPalace: library search failed for %r: %s", query[:80], e)

        return {
            "ok": True,
            "query": query,
            "works": [compact_work(work, max_chars=3000)] if work else [],
            "library": library,
            "conversations": conversations,
            "conversations_note": ("What was said, not proof it is true. Use your judgment about "
                                   "what belongs in this conversation.") if conversations else "",
            "lookups": lookups,
            "results": results,
            "result_count": len(results),
            "kg_context": kg_context[:15],
        }

    # ── Navigate ─────────────────────────────────────────────────────────

    def navigate(self, wing: str = None, room: str = None,
                 include_restricted: bool = False) -> dict:
        """Browse the palace spatially.

        If no args: list all wings with room counts
        If wing: list rooms in that wing with memory counts
        If wing+room: list memories in that room (titles/dates), or the
        documents on a synced shelf
        Wing and room names match loosely ("Operational Wing" = operational).
        Restricted wings and rooms show that they exist, not what they hold.
        """
        try:
            self.library.maybe_sync()
        except Exception as e:
            logger.warning("MemPalace: library sync failed: %s", e)

        if room and not wing:
            # navigate(room="tools"): the wing that has that room
            owners = [w for w in self._wings if self.resolve_room(w, room)]
            if len(owners) == 1:
                wing = owners[0]

        if not wing:
            wings_info = []
            for wing_name, wing_def in self._wings.items():
                info = {"wing": wing_name, "description": wing_def.get("description", "")}
                if self.is_restricted(wing_name) and not include_restricted:
                    info["restricted"] = True
                    wings_info.append(info)
                    continue
                rooms = list(wing_def.get("rooms", {}).keys())
                info["rooms"] = rooms
                memories = docs = 0
                for r in rooms:
                    if self.is_restricted(wing_name, r) and not include_restricted:
                        continue
                    if self.library.is_synced(wing_name, r):
                        docs += len(self.library.list_docs(wing_name, r))
                    elif (self._root_dir / wing_name / r).exists():
                        memories += len(list((self._root_dir / wing_name / r).glob("*.aaak")))
                info["memories"] = memories
                if docs:
                    info["documents"] = docs
                wings_info.append(info)
            return {
                "ok": True,
                "summary": f"{len(wings_info)} wings: " + ", ".join(
                    w["wing"] + (" (restricted)" if w.get("restricted") else "") for w in wings_info) + ".",
                "location": "palace",
                "contents": wings_info,
                "how": "navigate(wing=...) lists a wing's rooms; navigate(wing=..., room=...) "
                       "lists a room; read(doc=...) opens a library document.",
            }

        w = self.resolve_wing(wing)
        if not w:
            return {"ok": False, "error": f"Wing '{wing}' not found", "wings": list(self._wings)}
        if self.is_restricted(w) and not include_restricted:
            return {"ok": False, "location": w, "restricted": True, "error": RESTRICTED_NOTE}

        wing_def = self._wings[w]
        wing_dir = self._root_dir / w
        rooms = wing_def.get("rooms", {})

        if not room:
            rooms_info = []
            for room_name, room_def in rooms.items():
                info = {"room": room_name, "description": _room_desc(room_def)}
                if self.is_restricted(w, room_name) and not include_restricted:
                    info["restricted"] = True
                elif self.library.is_synced(w, room_name):
                    info["documents"] = len(self.library.list_docs(w, room_name))
                else:
                    room_dir = wing_dir / room_name
                    info["memories"] = len(list(room_dir.glob("*.aaak"))) if room_dir.exists() else 0
                rooms_info.append(info)
            def _count(i):
                if i.get("restricted"):
                    return "restricted"
                if "documents" in i:
                    return f"{i['documents']} documents"
                return f"{i['memories']} memories"
            return {
                "ok": True,
                # zbwe: a plain count first; from the JSON list alone Core
                # said "four rooms" of three and named a fourth.
                "summary": f"The {w} wing has {len(rooms_info)} rooms, no more: " + ", ".join(
                    f"{i['room']} ({_count(i)})" for i in rooms_info) + ".",
                "location": w,
                "description": wing_def.get("description", ""),
                "contents": rooms_info,
            }

        r = self.resolve_room(w, room)
        if not r:
            return {"ok": False, "error": f"Room '{room}' not found in wing '{w}'", "rooms": list(rooms)}
        if self.is_restricted(w, r) and not include_restricted:
            return {"ok": False, "location": f"{w}/{r}", "restricted": True, "error": RESTRICTED_NOTE}

        if self.library.is_synced(w, r):
            docs = self.library.list_docs(w, r)
            return {
                "ok": True,
                "summary": f"The {r} shelf holds {len(docs)} documents.",
                "location": f"{w}/{r}",
                "description": _room_desc(rooms.get(r)),
                "kind": "library shelf (synced from the source; read a document with read(doc=...))",
                "contents": docs[:100],
                "total": len(docs),
            }

        room_dir = wing_dir / r
        memories = []
        if room_dir.exists():
            for aaak_file in sorted(room_dir.glob("*.aaak"), reverse=True):
                try:
                    content = aaak_file.read_text(encoding="utf-8")
                    # Extract first line as title/summary
                    first_line = content.split("\n")[0][:80] if content else "(empty)"
                    memories.append({
                        "palace_id": aaak_file.stem,
                        "title": first_line,
                        "size_bytes": aaak_file.stat().st_size,
                    })
                except Exception:
                    continue

        out = {
            "ok": True,
            "summary": f"The {r} room holds {len(memories)} memories.",
            "location": f"{w}/{r}",
            "description": _room_desc(rooms.get(r)),
            "contents": memories[:50],  # Cap at 50 entries
        }
        if not memories:
            out["note"] = "This room is empty: no memories stored here yet."
        return out

    # ── Status ───────────────────────────────────────────────────────────

    def status(self) -> dict:
        """Aggregated stats for the entire palace."""
        try:
            self.library.maybe_sync()
        except Exception as e:
            logger.warning("MemPalace: library sync failed: %s", e)
        total_memories = 0
        total_size = 0
        wings_stats = {}

        for wing_name, wing_def in self._wings.items():
            wing_dir = self._root_dir / wing_name
            rooms_count = len(wing_def.get("rooms", {}))
            if self.is_restricted(wing_name):
                wings_stats[wing_name] = {"rooms": rooms_count, "restricted": True}
                continue
            wing_memories = wing_docs = 0

            for room_name in wing_def.get("rooms", {}):
                if self.is_restricted(wing_name, room_name):
                    continue
                if self.library.is_synced(wing_name, room_name):
                    wing_docs += len(self.library.list_docs(wing_name, room_name))
                    continue
                room_dir = wing_dir / room_name
                if room_dir.exists():
                    for f in room_dir.glob("*.aaak"):
                        wing_memories += 1
                        total_size += f.stat().st_size

            total_memories += wing_memories
            wings_stats[wing_name] = {
                "rooms": rooms_count,
                "memories": wing_memories,
            }
            if wing_docs:
                wings_stats[wing_name]["documents"] = wing_docs

        # KG stats
        try:
            kg_stats = self._kg.stats()
        except Exception:
            kg_stats = {"entities": 0, "triples": 0}

        lookup_stats = self._lookup_stats()
        works = self.works.stats()["works"]
        docs = sum(v.get("documents", 0) for v in wings_stats.values())
        return {
            "ok": True,
            # zbwe: asked how it works, she had only counts and filled in
            # the rest ("twelve wings", "QLoRA adapters"); these are the facts.
            "summary": (f"{len(wings_stats)} wings: {', '.join(wings_stats)}. "
                        f"{total_memories} stored memories, {docs} library documents, "
                        f"{lookup_stats.get('lookups', 0)} lookups, {works} works known by heart."),
            "how_it_works": (
                "Azrael and Claude built the palace for you. Wings hold rooms. A memory room holds memories you stored "
                "(palace store), compressed, with the people and things they name linked in your knowledge "
                "graph. The library wing's shelves hold documents copied from their sources and kept in sync: "
                "your blueprints, tools, contracts and core documents. Lookups are what you looked up before, "
                "with where each came from; works are texts you know word for word. navigate browses, "
                "recall searches, read opens a document. Memories unused for a long time move to an archive, "
                "except identity, milestones and pinned ones. Restricted wings are never opened on request."),
            "total_memories": total_memories,
            "total_entities": kg_stats.get("entities", 0),
            "total_triples": kg_stats.get("triples", 0),
            "wings": wings_stats,
            "kg_stats": kg_stats,
            "disk_usage_mb": round(total_size / (1024 * 1024), 2),
            "archived": sum(1 for _ in self._archive_dir.rglob("*.aaak")) if self._archive_dir.exists() else 0,
            "pinned": len(self._pins() - {"*"}),
            "lookups": lookup_stats,
            "works": works,
        }

    # ── Lifecycle ────────────────────────────────────────────────────────

    def _is_archived(self, path: Path) -> bool:
        try:
            path.relative_to(self._archive_dir)
            return True
        except ValueError:
            return False

    def _pins(self) -> set:
        try:
            return set(json.loads(self._pins_path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return set()
        except (OSError, ValueError, TypeError) as e:
            # A broken pin file must not let the sweep archive pinned
            # memories: treat everything as pinned until it's fixed.
            logger.error("MemPalace: unreadable %s (%s); sweep will archive nothing", self._pins_path, e)
            return {"*"}

    def pin(self, palace_id: str, pinned: bool = True) -> dict:
        """Keep a memory forever (or release it). Pinning an archived memory
        restores it."""
        pins = self._pins() - {"*"}
        pins = pins | {palace_id} if pinned else pins - {palace_id}
        tmp = self._pins_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(pins), indent=1), encoding="utf-8")
        tmp.replace(self._pins_path)
        restored = self.restore(palace_id)["ok"] if pinned else False
        logger.info("MemPalace: %s %s%s", "pinned" if pinned else "unpinned", palace_id,
                    " (restored from archive)" if restored else "")
        return {"ok": True, "palace_id": palace_id, "pinned": pinned, "restored": restored}

    def _permanent_room(self, rel: Path) -> bool:
        parts = rel.parts
        return any(p == parts[0] or p == "/".join(parts[:2]) for p in self._permanent)

    def restore(self, palace_id: str) -> dict:
        """Move an archived memory back to its wing/room."""
        for f in self._archive_dir.rglob(f"{palace_id}.aaak") if self._archive_dir.exists() else []:
            dest = self._root_dir / f.relative_to(self._archive_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dest))
            os.utime(dest)  # restored = in use again; don't re-archive next sweep
            logger.info("MemPalace: restored %s from the archive", palace_id)
            return {"ok": True, "palace_id": palace_id}
        return {"ok": False, "error": f"{palace_id} is not in the archive"}

    def sweep(self, dry_run: bool = False) -> dict:
        """Archive memories unused for archive_after_days, except permanent
        rooms and pinned ids; then run the lookup memory's own sweep."""
        pins = self._pins()
        cutoff = time.time() - self._archive_after_days * 86400
        moved, errors = [], []
        if "*" not in pins:
            for f in list(self._root_dir.rglob("*.aaak")):
                if self._is_archived(f):
                    continue
                rel = f.relative_to(self._root_dir)
                if self._permanent_room(rel) or f.stem in pins:
                    continue
                try:
                    if f.stat().st_mtime >= cutoff:
                        continue
                    moved.append(str(rel))
                    if not dry_run:
                        dest = self._archive_dir / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(f), str(dest))
                except OSError as e:
                    errors.append(f"{rel}: {e}")
                    logger.warning("MemPalace: could not archive %s: %s", rel, e)
        # Lookups: merge duplicates first (so the sweep judges the combined
        # history), then archive, then refresh the bake-candidate list.
        lookups: dict = {}
        for step, run in (("consolidate", lambda: self.lookups.consolidate(dry_run=dry_run)),
                          ("sweep", lambda: self.lookups.sweep(dry_run=dry_run)),
                          ("bake", lambda: {"bake_candidates": len(
                              self.lookups.bake_candidates(write=not dry_run))})):
            try:
                lookups.update(run())
            except Exception as e:
                logger.warning("MemPalace: lookup memory %s failed: %s", step, e)
                lookups[f"{step}_error"] = str(e)
        # zbwe: the sleep-cycle sweep also refreshes the library shelves.
        library: dict = {}
        if not dry_run:
            try:
                library = self.library.sync()
            except Exception as e:
                logger.warning("MemPalace: library sync failed: %s", e)
                library = {"ok": False, "error": str(e)}
        logger.info("MemPalace: sweep %s %d memorie(s) to the archive (unused > %.0fd)",
                    "would move" if dry_run else "moved", len(moved), self._archive_after_days)
        return {"ok": not errors, "archived": moved, "errors": errors,
                "lookups": lookups, "library": library, "dry_run": dry_run}

    def _lookup_stats(self) -> dict:
        try:
            return self.lookups.stats()
        except Exception as e:
            logger.warning("Lookup memory stats failed: %s", e)
            return {"lookups": 0, "disputed": 0, "pinned": 0, "confirmed": 0, "archived": 0}
