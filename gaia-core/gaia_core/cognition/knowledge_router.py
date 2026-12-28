"""
Knowledge Router — unified retrieval with trust-tiered grounding.

Implements a Memento-style Read-Write-Reflect loop across all knowledge sources:
  1. MemPalace (local structured knowledge) — highest trust
  2. Knowledge Graph (entity relationships) — high trust
  3. Vector Store (semantic search) — medium trust
  4. Web Search (external) — lowest trust, requires citation

After response, optionally writes new knowledge back (skill creation).

Replaces the disconnected pre-inference grounding in agent_core.py with
a unified pipeline that queries ALL knowledge sources in priority order.
"""

import json
import re
import logging
import os
import contextlib
import time
from dataclasses import dataclass, field
from gaia_common.utils.lookup_memory import LOW_TRUST, TRUST_WORDS, provenance_note, trust_level, trust_rank
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("GAIA.KnowledgeRouter")


@dataclass
class GroundingResult:
    """Result from a knowledge retrieval attempt."""
    source: str           # "mempalace", "journal", "kg", "vector", "web", "system", "memory", "study"
    trust_tier: str       # a level of gaia_common.utils.lookup_memory.TRUST_LEVELS
    content: str          # The actual knowledge text
    url: str = ""         # Source URL (for web results)
    utility_score: float = 1.0  # Memento-style trust score (0-1)
    query: str = ""
    # Lookup memory (0vuz): provenance for citing and revalidating.
    title: str = ""
    retrieved_at: str = ""
    stale: bool = False
    score: float = 0.0
    question_match: float = 0.0
    memory_id: str = ""
    read: bool = False    # e8hf: the section of a page that answers the question
    # 6afh: how close the question is to one this record answered well /
    # failed to answer before (lookup memory feedback).
    confirmed_match: float = 0.0
    unhelpful_match: float = 0.0


@dataclass
class GroundingContext:
    """Aggregated grounding from all sources."""
    results: List[GroundingResult] = field(default_factory=list)
    elapsed_ms: float = 0.0
    sources_queried: List[str] = field(default_factory=list)
    # 6afh: the question lookup memory was asked — feedback on the answer
    # goes back under this same question, so a later recall can match it.
    query: str = ""
    # yj81.1: how long each source took (ms), for the summary line: one
    # lookup took 13 s in a source no other run could make slow.
    source_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def has_grounding(self) -> bool:
        return len(self.results) > 0

    @property
    def best_result(self) -> Optional[GroundingResult]:
        if not self.results:
            return None
        # Highest trust, then highest utility score
        return max(self.results, key=lambda r: (trust_rank(r.trust_tier), r.utility_score))

    def format_for_prompt(self, max_chars: int = 600) -> str:
        """Format grounding results for injection into the model prompt."""
        if not self.results:
            return ""
        parts = []
        remaining = max_chars
        for r in sorted(self.results, key=lambda x: (trust_rank(x.trust_tier), x.utility_score), reverse=True):
            entry = f"({TRUST_WORDS.get(r.trust_tier, 'unknown source')}) {r.content[:remaining]}"
            if r.url:
                entry += f" (Source: {r.url})"
            parts.append(entry)
            remaining -= len(entry)
            if remaining <= 50:
                break
        return "\n".join(parts)


# ── Skill Utility Scores ─────────────────────────────────────────────
# Track success/failure rates per query domain for Memento-style learning.
# Stored in a simple JSON file for persistence across restarts.

_UTILITY_SCORES_PATH = "/shared/knowledge_router/utility_scores.json"
_utility_scores: Dict[str, float] = {}


def _load_utility_scores():
    """Load utility scores from disk."""
    global _utility_scores
    try:
        import os
        if os.path.exists(_UTILITY_SCORES_PATH):
            with open(_UTILITY_SCORES_PATH) as f:
                _utility_scores = json.load(f)
    except Exception:
        _utility_scores = {}


def _save_utility_scores():
    """Persist utility scores to disk."""
    try:
        import os
        os.makedirs(os.path.dirname(_UTILITY_SCORES_PATH), exist_ok=True)
        with open(_UTILITY_SCORES_PATH, "w") as f:
            json.dump(_utility_scores, f, indent=2)
    except Exception:
        logger.debug("Failed to save utility scores", exc_info=True)


def record_outcome(query_domain: str, source: str, success: bool):
    """Record whether a knowledge source gave a good answer for a domain.

    Memento-style utility scoring: success bumps score up, failure bumps down.
    Over time, the system learns which sources are reliable for which domains.
    """
    key = f"{query_domain}:{source}"
    current = _utility_scores.get(key, 0.5)
    if success:
        _utility_scores[key] = min(1.0, current + 0.1)
    else:
        _utility_scores[key] = max(0.0, current - 0.15)  # Failures penalized more
    _save_utility_scores()
    logger.debug("Utility score %s: %.2f → %.2f (%s)",
                 key, current, _utility_scores[key], "success" if success else "failure")


def get_utility_score(query_domain: str, source: str) -> float:
    """Get the utility score for a source in a domain."""
    return _utility_scores.get(f"{query_domain}:{source}", 0.5)


# ── Knowledge Source Queries ──────────────────────────────────────────

def _query_journal(query: str, k: int = 3, body_chars: int = 320) -> List[GroundingResult]:
    """Search GAIA's self-narrative journal for past entries that match.

    Phase D of vam — surfaces consolidation/reflection entries when a
    user references past events ("remember when...", "that day we...").
    Trust level is reflection (8wom.2): these entries are GAIA's own narrative,
    written in sleep from LiteJournal ticks + samvega artifacts. They are hers,
    but not a record: 2026-12-03 they held events that never happened, and as
    "my own notes" they answered questions about her past. So they come last,
    say what they are, and don't count as an answer about her.
    """
    results: List[GroundingResult] = []
    try:
        from gaia_core.memory.journal import search_entries
    except Exception as e:
        logger.debug("Journal search unavailable: %s", e)
        return results
    try:
        # 8xr4.19: skip the 'cognition' stream. Those are per-turn deliberation
        # transcripts — a record of what she SAID, not of what is true — and
        # they outnumber the narrative streams ~150:1, so they won nearly every
        # search. Fed back as grounding, a confabulated answer from the
        # previous turn came back as "evidence" for the next one.
        hits = [
            (entry, score)
            for entry, score in search_entries(query, k=k * 4)
            if getattr(entry, "context", "self") != "cognition"
        ][:k]
        for entry, score in hits:
            body = (entry.body or "").strip()
            if len(body) > body_chars:
                body = body[:body_chars].rstrip() + "…"
            tag_blurb = ", ".join(entry.tags or []) or "—"
            content = (
                f"Journal entry {entry.id} (sig {entry.significance}, "
                f"tags: {tag_blurb}): {body}"
            )
            # Map relevance score (typically 1.0–~6.0) to utility 0–1
            utility = min(1.0, score / 6.0 + 0.2)
            results.append(GroundingResult(
                source="journal",
                trust_tier="reflection",
                content=content,
                utility_score=utility,
                query=query,
            ))
    except Exception:
        logger.debug("Journal search failed", exc_info=True)
    return results


def _query_mempalace(query: str, timeout: float = 2.0) -> List[GroundingResult]:
    """Search MemPalace for local structured knowledge."""
    results = []
    try:
        from gaia_core.utils import mcp_client
        raw = mcp_client.call_jsonrpc("palace_recall", {
            "query": query, "top_k": 2,  # palace_recall reads top_k (was max_results)
            # Lookup memory is queried on its own step (1a); don't count it twice.
            "include_lookups": False,
        })
        # Parse MCP response
        inner = raw
        if isinstance(raw, dict):
            inner = raw.get("response", raw)
            if isinstance(inner, dict):
                inner = inner.get("result", inner)

        memories = []
        if isinstance(inner, dict):
            memories = inner.get("memories", inner.get("results", []))
        elif isinstance(inner, list):
            memories = inner

        for mem in memories[:2]:
            content = mem.get("content", mem.get("body", "")) if isinstance(mem, dict) else str(mem)
            if _AAAK_RECORD_RE.match(content or ""):
                # 0vuz: AAAK-only memories ("0:ACT+KIN+ART|actually_king_arthur|…")
                # hold codes, not facts; they also satisfied
                # ground_query's local_has_answer and switched off the web.
                logger.debug("MemPalace: skipping AAAK-only memory %s", mem.get("palace_id", "?") if isinstance(mem, dict) else "?")
                continue
            if content and len(content) > 10:
                tier, content = _remembered(content[:300], _teller_of(mem))
                results.append(GroundingResult(
                    source="mempalace",
                    trust_tier=tier,
                    content=content,
                    utility_score=get_utility_score("general", "mempalace"),
                    query=query,
                ))
    except Exception as e:
        logger.debug("MemPalace query failed: %s", e)
    return results


def _lookup_text(hit: dict) -> str:
    """A remembered lookup as prompt text. A told fact says so wherever it's
    read (anyone can tell her anything); one not from the operator is quoted
    as untrusted text."""
    from gaia_common.utils.untrusted import defuse, mark_untrusted
    snippet = str(hit.get("snippet") or "")
    if not hit.get("told_by"):
        return defuse(snippet)
    if not any(isinstance(t, dict) and t.get("operator") for t in hit.get("told_by") or []):
        snippet = mark_untrusted(snippet, "memory")
    else:
        snippet = defuse(snippet)
    return f"{snippet} ({provenance_note(hit)})"


def _teller_of(mem) -> Optional[str]:
    """Who asked for a palace memory to be kept, when it wasn't the operator
    or her own work; None otherwise (entries from before this was recorded
    included)."""
    stored_by = mem.get("stored_by") if isinstance(mem, dict) else None
    if isinstance(stored_by, dict) and not stored_by.get("operator"):
        return str(stored_by.get("who") or "someone")
    return None


def _remembered(content: str, teller: Optional[str]) -> tuple:
    """(trust tier, prompt text) for a remembered entry. One someone else had
    her keep is what they told her, quoted as untrusted text; her own and the
    operator's stay her notes, with any markup in them made inert."""
    from gaia_common.utils.untrusted import defuse, mark_untrusted
    if teller:
        return "told", f"told by {teller}: {mark_untrusted(content, 'memory')}"
    return "own_record", defuse(content)


_AAAK_RECORD_RE = re.compile(r"^\w+\|\w+\|\d{4}-\d{2}-\d{2}\|")

# Lookup memory (0vuz). A fresh hit that is relevant (score) AND was looked
# up for much the same question (question_match) answers in place of a fresh
# search; other hits ride along with the web results. Relevance alone isn't
# enough: in the live test the sword's-*name* results scored 0.75 for "Where
# did he get the sword?" (same subject words), the search was skipped, and
# Core answered "Morgan Le Fay".
#
# 6afh: being retrieved FOR a question isn't proof a record ANSWERS it (the
# Excalibur pages stored for "where did he get it" never say where). So
# memory alone answers only when a record was confirmed — an earlier answer
# from it held up (lookup_memory.feedback) — for much the same question.
MAX_WORK_GROUNDING_CHARS = 2500  # Of a whole poem or speech, in Core's 4K context
# Unconfirmed memory rides along with a fresh search; records that failed
# this question before are dropped.
LOOKUP_MIN_SCORE = 0.34
STRONG_MEMORY_SCORE = 0.5
STRONG_QUESTION_MATCH = 0.6


def _mcp_result(raw: Any) -> Any:
    """Unwrap mcp_client.call_jsonrpc's {"response": {"result": ...}}."""
    inner = raw
    if isinstance(raw, dict):
        inner = raw.get("response", raw)
        if isinstance(inner, dict):
            inner = inner.get("result", inner)
    return inner


def _query_work_memory(query: str) -> List[GroundingResult]:
    """The words of a work she knows, when a question names it. Two sites
    agreed on them when she learned it, so they need no fresh search."""
    try:
        from gaia_core.utils import mcp_client
        hit = _mcp_result(mcp_client.call_jsonrpc("palace_recall_work", {"query": query, "mentioned": True}))
    except Exception as e:
        logger.debug("Work memory recall failed: %s", e)
        return []
    if not (isinstance(hit, dict) and hit.get("found") and hit.get("text")):
        return []
    sources = hit.get("sources") or [{}]
    return [GroundingResult(
        source="memory", trust_tier="corroborated", content=hit["text"][:MAX_WORK_GROUNDING_CHARS],
        url=sources[0].get("url", ""), query=query, title=hit.get("name", ""),
        retrieved_at=hit.get("learned", ""), score=1.0,
        question_match=1.0, confirmed_match=1.0,
    )]


def _query_lookup_memory(query: str, top_k: int = 3,
                         min_score: float = LOOKUP_MIN_SCORE) -> List[GroundingResult]:
    """What GAIA looked up before that bears on ``query`` (gaia-mcp captures
    every web search/fetch into the palace's lookup memory)."""
    results: List[GroundingResult] = _query_work_memory(query)
    try:
        from gaia_core.utils import mcp_client
        inner = _mcp_result(mcp_client.call_jsonrpc("palace_recall_lookup", {
            "query": query, "top_k": top_k, "min_score": min_score,
        }))
        hits = inner.get("results", []) if isinstance(inner, dict) else []
        for hit in hits:
            if not isinstance(hit, dict) or not hit.get("snippet"):
                continue
            results.append(GroundingResult(
                source="memory",
                trust_tier=trust_level(hit),
                # A told fact says so wherever it's read: anyone can tell her anything.
                content=_lookup_text(hit),
                url=hit.get("url", ""),
                query=query,
                title=hit.get("title") or hit.get("domain") or "",
                retrieved_at=hit.get("retrieved_at", ""),
                stale=bool(hit.get("stale")),
                score=float(hit.get("score") or 0.0),
                question_match=float(hit.get("question_match") or 0.0),
                memory_id=hit.get("id", ""),
                confirmed_match=float(hit.get("confirmed_match") or 0.0),
                unhelpful_match=float(hit.get("unhelpful_match") or 0.0),
            ))
    except Exception as e:
        logger.debug("Lookup memory recall failed: %s", e)
    failed = [r for r in results if r.unhelpful_match >= STRONG_QUESTION_MATCH]
    if failed:
        logger.info("KnowledgeRouter: dropping %d remembered lookup(s) that failed this question before",
                    len(failed))
    return [r for r in results if r.unhelpful_match < STRONG_QUESTION_MATCH]


_ABOUT_HER_RE = re.compile(r"\b(?:you|your|yours|yourself|gaia|we|our|us)\b", re.IGNORECASE)


def _local_answers(results: List[GroundingResult], query: str) -> bool:
    """Whether what she already has saves a web search. What she measured does.
    Her own notes do only for a question about her: as "verified_local", any
    journal line mentioning a word in the question switched off the web."""
    if any(r.trust_tier == "observed" and len(r.content) > 50 for r in results):
        return True
    # oeql: a strong match in her study notes (checked against the page she
    # read, cited by it): the web would only crowd out what she studied
    if any(r.source == "study" and r.score >= STUDY_STRONG for r in results):
        return True
    return bool(_ABOUT_HER_RE.search(query or "")) and any(
        r.trust_tier == "own_record" and len(r.content) > 50 for r in results)


def weakest_last(results: List[GroundingResult]) -> List[GroundingResult]:
    """Only the first few results reach her, so what is merely told or disputed
    goes behind the rest, and her own sleep reflections behind that (8wom.2:
    they're not a record). Otherwise the order stands: a record of her own
    can be the right answer to a question about herself, whatever a web page
    outranks."""
    return sorted(results, key=lambda r: 2 if r.trust_tier == "reflection"
                  else int(r.trust_tier in LOW_TRUST))


def _strong_memory(results: List[GroundingResult]) -> bool:
    """A fresh, relevant record already confirmed for (nearly) this question."""
    return any(r.source == "memory" and not r.stale and r.trust_tier not in LOW_TRUST
               and r.score >= STRONG_MEMORY_SCORE
               and r.question_match >= STRONG_QUESTION_MATCH
               and r.confirmed_match >= STRONG_QUESTION_MATCH for r in results)


def _asked_before(results: List[GroundingResult]) -> bool:
    """She looked up (nearly) this question before, whatever came of it."""
    return any(r.source == "memory" and r.question_match >= STRONG_QUESTION_MATCH for r in results)


def _dispute_memory(results: List[GroundingResult]) -> None:
    """Mark the remembered lookups behind a disputed answer for revalidation.
    Called BEFORE the fresh search: any the search returns again are
    refreshed by gaia-mcp's capture (clearing the mark); the rest stay
    flagged and can't stand in for a lookup until re-confirmed."""
    ids = [r.memory_id for r in results if r.source == "memory" and r.memory_id]
    if not ids:
        return
    try:
        from gaia_core.utils import mcp_client
        mcp_client.call_jsonrpc("palace_dispute_lookup", {"ids": ids})
        for r in results:
            r.stale = True
        logger.info("KnowledgeRouter: %d remembered lookup(s) marked for revalidation", len(ids))
    except Exception as e:
        logger.warning("Could not mark remembered lookups for revalidation: %s", e)


STUDY_MIN_SCORE = 0.45
# Strong enough that a question classed as chat is really about what she studied
STUDY_STRONG = 0.5


def _study_header(path: str) -> tuple:
    """(topic, source url) from a study note's header ('# topic', 'Source: url')."""
    topic, url = "", ""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f.read(600).splitlines():
                if line.startswith("# ") and not topic:
                    topic = line[2:].strip()
                elif line.startswith("Source:") and not url:
                    url = line.split(":", 1)[1].strip()
    except OSError:
        pass
    return topic, url


def _query_studies(query: str, top_k: int = 2) -> List[GroundingResult]:
    """Her study notes (study_syllabus.py: each line checked against the page
    she read), with the page they came from, so she cites what she read and
    an engineering intern looks it up instead of guessing (oeql, 2026-11-19:
    adapters held the facts but invented sources for what they didn't know)."""
    from gaia_common.utils.vector_indexer import VectorIndexer
    try:
        hits = VectorIndexer.instance("studies").query(query, top_k=top_k)
    except Exception:
        logger.debug("Study notes unavailable", exc_info=True)
        return []
    out = []
    for h in hits:
        if h.get("score", 0) < STUDY_MIN_SCORE or not h.get("text"):
            continue
        topic, url = _study_header(h.get("filename") or "")
        body = "\n".join(ln for ln in h["text"].splitlines()
                         if not ln.startswith(("# ", "Source:", "Unit:"))).strip()
        out.append(GroundingResult(
            source="study", trust_tier="looked_up", url=url, title=topic, query=query,
            score=float(h["score"]),
            content=body))
    # An acronym in the question that a note's title names (CFR, IBC, LRFD):
    # embeddings score a bare acronym near nothing ("what is CFR" -> 0 against
    # her own CFR note, 2026-11-20), so it is matched by its letters.
    seen = {r.title: r for r in out}
    for note in _notes_naming(_ACRONYM_RE.findall(query or "")):
        topic, url = _study_header(str(note))
        if topic in seen:
            # found by meaning too, just under the bar (0.497): the acronym
            # names it, so it is a strong match
            seen[topic].score = max(seen[topic].score, STUDY_STRONG)
            continue
        try:
            body = "\n".join(ln for ln in note.read_text(encoding="utf-8").splitlines()
                             if not ln.startswith(("# ", "Source:", "Unit:"))).strip()
        except OSError:
            continue
        r = GroundingResult(source="study", trust_tier="looked_up", url=url, title=topic, query=query,
                            score=STUDY_STRONG, content=body[:3000])
        seen[topic] = r
        out.append(r)
        if len(out) >= top_k + 1:
            break
    return out


_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,6}\b")
_ACRONYM_SKIP = {"GAIA", "OK", "I", "AI", "US", "USA", "PDF", "URL", "FYI", "LOL"}


def _notes_naming(acronyms) -> list:
    """Study notes whose title holds one of these acronyms as a word."""
    wanted = [a for a in dict.fromkeys(acronyms) if a not in _ACRONYM_SKIP]
    if not wanted:
        return []
    import os as _os
    from pathlib import Path as _Path
    root = _Path(_os.environ.get("STUDY_DIR", "/knowledge/studies"))
    found = []
    for note in sorted(root.glob("*/notes/*.md")):
        topic, _ = _study_header(str(note))
        if any(re.search(rf"\b{re.escape(a)}\b", topic) for a in wanted):
            found.append(note)
    return found[:3]


def _query_knowledge_graph(query: str) -> List[GroundingResult]:
    """Search the knowledge graph for entity relationships."""
    results = []
    try:
        from gaia_core.utils import mcp_client
        raw = mcp_client.call_jsonrpc("kg_query", {
            "query": query, "max_results": 3
        })
        inner = raw
        if isinstance(raw, dict):
            inner = raw.get("response", raw)
            if isinstance(inner, dict):
                inner = inner.get("result", inner)

        triples = []
        if isinstance(inner, dict):
            triples = inner.get("triples", inner.get("results", []))
        elif isinstance(inner, list):
            triples = inner

        for triple in triples[:3]:
            if isinstance(triple, dict):
                subj = triple.get("subject", "")
                pred = triple.get("predicate", "")
                obj = triple.get("object", "")
                content = f"{subj} {pred} {obj}"
            else:
                content = str(triple)
            if content and len(content) > 5:
                from gaia_common.utils.knowledge_graph import told_by_of
                tier, content = _remembered(content[:200], told_by_of(
                    triple.get("source") if isinstance(triple, dict) else None))
                results.append(GroundingResult(
                    source="kg",
                    trust_tier=tier,
                    content=content,
                    utility_score=get_utility_score("general", "kg"),
                    query=query,
                ))
    except Exception as e:
        logger.debug("KG query failed: %s", e)
    return results


def _names_campaign(query: str) -> bool:
    """Whether the query names an entry of the private campaign (ndnw)."""
    try:
        from gaia_core.cognition.campaign_scope import campaign_entries_in
        return bool(campaign_entries_in(query))
    except Exception:
        logger.debug("campaign name check failed", exc_info=True)
        return False


def _query_web(query: str, max_results: int = 2, snippet_chars: int = 250) -> List[GroundingResult]:
    """Search the web for external knowledge.

    Never with a campaign name in it (ndnw, 2026-12-16): the campaign is
    private and mostly DM-only, and questions about it went to a public
    search engine word for word (a question about one of its places, verbatim). The
    campaign itself is where those answers are."""
    if _names_campaign(query):
        logger.info("Web search skipped: the query names a campaign entry")
        return []
    results = []
    try:
        from gaia_core.utils import mcp_client
        raw = mcp_client.call_jsonrpc("web_search", {
            "query": query[:120], "max_results": max_results
        })
        inner: Any = raw
        if isinstance(raw, dict):
            inner = raw.get("response", raw)
            if isinstance(inner, dict):
                inner = inner.get("result", inner)
            if isinstance(inner, dict):
                inner = inner.get("results", [])

        if isinstance(inner, list):
            for r in inner[:max_results]:
                snippet = r.get("snippet", "")
                title = r.get("title", "")
                url = r.get("url", "")
                if snippet:
                    results.append(GroundingResult(
                        source="web",
                        trust_tier="looked_up",
                        content=f"{title}: {snippet[:snippet_chars]}",
                        url=url,
                        utility_score=get_utility_score("general", "web"),
                        query=query,
                        # gaia-mcp remembered it; feedback goes to this record.
                        memory_id=r.get("memory_id", ""),
                    ))
    except Exception as e:
        logger.debug("Web search failed: %s", e)
    return results


READ_CHARS = 1500


_ADDRESS_RE = re.compile(r"^\s*(?:(?:hey|hi|ok(?:ay)?|so)[,.!]?\s+)?gaia[,.!:]?\s+", re.IGNORECASE)
_SEARCH_STOP = frozenset("""a an the of in on at to for from by with as is are was were be been has have had
do does did what which who whom whose when where why how this that these those it its today now currently
current as of please tell me you your can could would will should there their they them state""".split())


def _search_terms(text: str) -> str:
    """The content words of a question, for a search engine."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.'-]*", text or "")
    return " ".join(w for w in words if w.lower() not in _SEARCH_STOP)[:200]


def _on_topic(results: List[GroundingResult], question: str) -> List[GroundingResult]:
    """Search results that share at least two of the question's terms (or its
    only one). For "code year IBC Washington adopted" a search engine gave
    Visual Studio Code and Code.org, which she then answered around."""
    terms = {w.lower() for w in _search_terms(question).split() if not w.isdigit()}
    if not terms:
        return results
    need = min(2, len(terms))
    kept = []
    for r in results or []:
        text = f"{getattr(r, 'title', '')} {r.content} {r.url}".lower()
        if sum(1 for t in terms if t in text) >= need:
            kept.append(r)
    if len(kept) < len(results or []):
        logger.info("KnowledgeRouter: dropped %d off-topic search result(s)", len(results) - len(kept))
    return kept


def reading_order(results: List[GroundingResult]) -> List[GroundingResult]:
    """Which pages to try reading, best first (wsjn). A remembered lookup
    goes ahead of this search's results only if it was looked up for (nearly)
    this question; one that merely shares words with it goes after them.
    Memory came first regardless, and "What is the closest star to Earth?"
    read Mount Everest (its page says "Earth" and "closest") ahead of the two
    results about stars, then answered "not sure" (2026-11-25)."""
    asked = [r for r in results if r.source == "memory" and r.question_match >= STRONG_QUESTION_MATCH]
    web = [r for r in results if r.source == "web"]
    rest = [r for r in results if r.source == "memory" and r.question_match < STRONG_QUESTION_MATCH]
    return asked + web + rest


def _read_top_result(question: str, web_results: List[GroundingResult]) -> Optional[GroundingResult]:
    """The section of the top web result that answers `question`, for a
    question about the world by name (e8hf). None otherwise or on failure."""
    from gaia_core.cognition.nlu.intent_detection import is_world_question, is_worked_problem
    if not (is_world_question(question) or is_worked_problem(question)):
        return None
    from gaia_core.utils import mcp_client
    from gaia_common.utils.doc_sections import excerpt_for
    # The first result that reads: a page off the trusted list or a PDF that
    # won't extract shouldn't leave her with only search snippets.
    for top in [r for r in web_results if r.url][:3]:
        try:
            raw = mcp_client.call_jsonrpc("web_fetch", {"url": top.url}, timeout=10)
            page = raw.get("response", raw) if isinstance(raw, dict) else {}
            page = page.get("result", page) if isinstance(page, dict) else {}
            text = (page.get("content") or "") if isinstance(page, dict) else ""
            if len(text) < 200:
                continue
            title = page.get("title") or top.title or top.url
            logger.info("KnowledgeRouter: read the part of %s that answers the question", top.url)
            return GroundingResult(
                source="web", trust_tier="looked_up",
                content=f"{title} (the part that answers the question):\n{excerpt_for(text, question, READ_CHARS)}",
                url=top.url, utility_score=top.utility_score, query=question, title=title, read=True)
        except Exception as e:
            logger.debug("Reading %s failed: %s", top.url, e)
    return None


_CLOCK_Q = re.compile(
    r"\bwhat(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+)?(?:time|date|day)\b|\bwhat\s+time\b|\bwhat\s+day\b"
    r"|\bcurrent\s+(?:time|date)\b|\btoday'?s\s+date\b|\bclock\b|\btime\s+is\s+it\b|\bwhat\s+date\b")
_UPTIME_Q = re.compile(
    r"\buptime\b|\bhow\s+long\s+(?:have\s+you|has\s+(?:gaia|the\s+system|it)|are\s+you)\s+been\s+(?:up|running|awake|on)\b"
    r"|\bbeen\s+running\b")


def _query_system_context(query: str) -> List[GroundingResult]:
    """Provide live system data for time/status/uptime questions.

    This is NOT the model answering — it's the SYSTEM providing verified
    sensor data. The model just needs to relay it.
    """
    results = []
    q = query.lower()
    # Asks for the clock or her uptime, not any message with "time" or "how
    # long" in it: "perception-reaction time of 2.5 seconds" fetched the
    # clock, which counts as a local answer and switched off the web search
    # for an AASHTO problem (2026-11-19); "how long is the FE exam?" got uptime.
    if _CLOCK_Q.search(q):
        from datetime import datetime, timezone, timedelta
        try:
            from gaia_common.utils.locality import local_now
            _now = local_now()
            _display = _now.strftime("%-I:%M %p %Z, %A %B %d, %Y")
            _utc = _now.astimezone(timezone.utc).strftime("%H:%M UTC")
            results.append(GroundingResult(
                source="system_clock",
                trust_tier="observed",
                content=f"The current time is {_display} ({_utc}).",
                utility_score=1.0,
                query=query,
            ))
            logger.info("SystemContext: clock → %s", _display)
        except Exception as e:
            logger.warning("SystemContext: clock query failed: %s", e)

    if _UPTIME_Q.search(q):
        try:
            with open("/proc/uptime") as f:
                uptime_secs = float(f.read().split()[0])
            hours = int(uptime_secs // 3600)
            mins = int((uptime_secs % 3600) // 60)
            results.append(GroundingResult(
                source="system_uptime",
                trust_tier="observed",
                content=f"System uptime: {hours} hours, {mins} minutes ({int(uptime_secs)} seconds total).",
                utility_score=1.0,
                query=query,
            ))
        except Exception:
            pass

    return results


# ── Main Router ───────────────────────────────────────────────────────

# Intents that should skip grounding (identity, tool operations, etc.)
_SKIP_GROUNDING_INTENTS = {
    "identity", "identity_query", "self_reference",
    "list_tools", "list_tree", "find_file", "read_file",
    "list_files", "write_file", "shell_command",
}


@contextlib.contextmanager
def _timed(ctx: "GroundingContext", source: str):
    t = time.perf_counter()
    try:
        yield
    finally:
        ctx.source_ms[source] = round((time.perf_counter() - t) * 1000, 1)


def ground_query(
    query: str,
    intent: str = "other",
    skip_web: bool = False,
    max_total_ms: float = 3000,
) -> GroundingContext:
    """Query all knowledge sources in priority order and return grounding context.

    Priority: MemPalace → KG → Web (if local sources insufficient)

    Args:
        query: The user's question
        intent: Detected intent (identity questions skip grounding)
        skip_web: If True, skip web search (for offline/fast mode)
        max_total_ms: Total time budget for all queries

    Returns:
        GroundingContext with results from all sources
    """
    if intent in _SKIP_GROUNDING_INTENTS:
        return GroundingContext()

    if not query or len(query.strip()) < 10:
        return GroundingContext()

    _load_utility_scores()
    t0 = time.time()
    ctx = GroundingContext(query=query)

    # 0. System context — live sensor data (time, uptime, GPU)
    # Highest trust — these are direct system readings, not model knowledge.
    try:
        with _timed(ctx, "system"):
            sys_results = _query_system_context(query)
        ctx.results.extend(sys_results)
        if sys_results:
            ctx.sources_queried.append("system")
            logger.info("KnowledgeRouter: System context returned %d results", len(sys_results))
    except Exception:
        pass

    # 1. MemPalace — local structured knowledge (highest trust)
    try:
        with _timed(ctx, "mempalace"):
            palace_results = _query_mempalace(query)
        ctx.results.extend(palace_results)
        ctx.sources_queried.append("mempalace")
        if palace_results:
            logger.info("KnowledgeRouter: MemPalace returned %d results", len(palace_results))
    except Exception:
        pass

    # 1a. Lookup memory (0vuz) — what she has looked up before, with its
    # source. A strong fresh hit makes the web search below unnecessary.
    try:
        with _timed(ctx, "memory"):
            memory_results = _query_lookup_memory(query)
        ctx.results.extend(memory_results)
        ctx.sources_queried.append("memory")
        if memory_results:
            logger.info("KnowledgeRouter: Lookup memory returned %d results (best %.2f)",
                        len(memory_results), memory_results[0].score)
    except Exception:
        logger.debug("Lookup memory step failed", exc_info=True)

    # 1a'. Her study notes, with the page each came from
    try:
        with _timed(ctx, "studies"):
            study_results = _query_studies(query)
        ctx.results.extend(study_results)
        ctx.sources_queried.append("studies")
        if study_results:
            logger.info("KnowledgeRouter: Study notes returned %d results (best %.2f)",
                        len(study_results), study_results[0].score)
    except Exception:
        logger.debug("Study notes step failed", exc_info=True)

    # 1b. Self-narrative journal — GAIA's own consolidation/reflection
    # entries. Same trust tier as MemPalace (local, structured, grounded
    # in LiteJournal + samvega), but distinct in voice — first-person
    # narrative that surfaces past events when the user references them.
    # e8hf: not for a question about the world by name. Her journal holds
    # her own earlier answers, made-up ones included ("a traitor opened his
    # vein"), and they came back as grounding for the same question.
    from gaia_core.cognition.nlu.intent_detection import is_world_question
    try:
        with _timed(ctx, "journal"):
            journal_results = [] if is_world_question(query) else _query_journal(query)
        ctx.results.extend(journal_results)
        ctx.sources_queried.append("journal")
        if journal_results:
            logger.info("KnowledgeRouter: Journal returned %d results", len(journal_results))
    except Exception:
        pass

    # 2. Knowledge Graph — entity relationships
    elapsed = (time.time() - t0) * 1000
    if elapsed < max_total_ms * 0.6:
        try:
            with _timed(ctx, "kg"):
                kg_results = _query_knowledge_graph(query)
            ctx.results.extend(kg_results)
            ctx.sources_queried.append("kg")
            if kg_results:
                logger.info("KnowledgeRouter: KG returned %d results", len(kg_results))
        except Exception:
            pass

    # 3. Web Search — external knowledge (lowest trust, always cite)
    # Only search if local sources didn't provide enough
    elapsed = (time.time() - t0) * 1000
    # krtr: who holds something now can't come from memory or weights; the
    # web is asked, with this year in the query.
    from gaia_core.cognition.nlu.intent_detection import is_current_question
    _current = is_current_question(query)
    local_has_answer = not _current and (_strong_memory(ctx.results) or _local_answers(ctx.results, query))
    if not skip_web and not local_has_answer and (_current or elapsed < max_total_ms * 0.8):
        try:
            from datetime import datetime as _dt
            _wq = _ADDRESS_RE.sub("", query).strip() or query
            web_results = _on_topic(_query_web(f"{_wq} {_dt.now().year}" if _current else _wq), _wq)
            if not web_results:
                # her whole message is a poor search: "GAIA, What code year of
                # the IBC has ... as of today?" found nothing where the terms
                # "IBC code year Washington" found five (Andy, 2026-11-19)
                _kw = _search_terms(_wq)
                if _kw and _kw.lower() != _wq.lower():
                    web_results = _on_topic(_query_web(f"{_kw} {_dt.now().year}" if _current else _kw), _wq)
            # oeql: an engineering question her notes don't cover; the page
            # she can read and cite is on a trusted site, so ask once more
            # toward Wikipedia when the first search found none there
            if any(r.source == "study" for r in ctx.results) and \
                    not any("wikipedia.org" in (r.url or "") for r in web_results):
                web_results = _query_web(f"{query} wikipedia")[:1] + web_results
            ctx.results.extend(web_results)
            ctx.sources_queried.append("web")
            if web_results:
                logger.info("KnowledgeRouter: Web returned %d results", len(web_results))
        except Exception:
            pass

    # e8hf: a search result or a remembered lookup is a page's lead; "how
    # did Talos die?" isn't in it, and both minds made the death up. For a
    # question about the world, the part of that page that answers it goes
    # first (a remembered lead skipped the search, and with it the reading).
    if not skip_web:
        # Only the first few results reach her: a lookup that merely shares
        # words ("galaxy" -> Star Trek) mustn't crowd out this search's own.
        if any(r.source == "web" for r in ctx.results):
            loose = [r for r in ctx.results if r.source == "memory" and r.question_match < STRONG_QUESTION_MATCH]
            ctx.results = [r for r in ctx.results if r not in loose] + loose
        read = _read_top_result(query, reading_order(ctx.results))
        if read:
            ctx.results.insert(0, read)

    ctx.elapsed_ms = (time.time() - t0) * 1000
    logger.info("KnowledgeRouter: %d results from %s in %.0fms (%s)",
                len(ctx.results), ctx.sources_queried, ctx.elapsed_ms, source_times(ctx))
    return ctx


def source_times(ctx: "GroundingContext") -> str:
    """'mempalace 30ms, studies 12000ms, ..., other 40ms': other is the rest
    of the lookup (web search, reading the top page, ordering)."""
    parts = [f"{k} {v:.0f}ms" for k, v in ctx.source_ms.items()]
    rest = ctx.elapsed_ms - sum(ctx.source_ms.values())
    return ", ".join(parts + [f"other {max(rest, 0.0):.0f}ms"])


_CONVERSATION_QUERY_STOPWORDS = frozenset("""
a an the and or but so of to in on at by for from with about into over as is
are was were be been being do does did didn't doesn't wasn't isn't weren't
aren't don't has have had it its it's he she they them his her their him this
that these those there here what which who whom whose when where why how can
could would should will shall may might must you your yours i me my we our us
tell know think thought sure please just really actually yes no not did get got
""".split())


def conversation_query(user_turns: List[str], max_chars: int = 120) -> str:
    """Keyword query built from the last few user turns, oldest first.

    A follow-up like "Didn't he get it from the lady in the lake?" names no
    one; searching it alone (or Stage 0's 'he' + 'sword') finds Onimusha and
    Roblox codes. The earlier turns carry the subject ("King Arthur's sword").
    """
    seen: List[str] = []
    for turn in user_turns:
        for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", turn or ""):
            w = word.strip("'-")
            if not w or w.lower() in _CONVERSATION_QUERY_STOPWORDS:
                continue
            if w.lower() not in (s.lower() for s in seen):
                seen.append(w)
    query = ""
    for w in seen:
        if len(query) + len(w) + 1 > max_chars:
            break
        query = f"{query} {w}".strip()
    return query


_SENTENCE_OPENERS = frozenset("""
according well sure okay ok however also then yes no great good oh hmm in on
from after before as at by for if once since when while
""".split())


def proper_nouns(text: str) -> str:
    """The capitalised, non-common words of an answer: its names ("Excalibur",
    "Lady") without its prose ("According to the legend, ...")."""
    out: List[str] = []
    for w in re.findall(r"\b[A-Z][\w'-]+", text or ""):
        low = w.lower()
        if low in _CONVERSATION_QUERY_STOPWORDS or low in _SENTENCE_OPENERS:
            continue
        if low not in (o.lower() for o in out):
            out.append(w)
    return " ".join(out)


def _name_key(word: str) -> str:
    return re.sub(r"'s$", "", word.lower())


def followup_context(turns: List[Dict[str, Any]], strip=lambda t: t) -> List[str]:
    """Context for a follow-up's search query, from the recent turns: the
    user's turns as they were, and from GAIA's answers only the names the
    conversation returns to — said in at least two of these turns, by
    either side. Those name the subject ("Excalibur", "Arthur"); a name
    said once is a particular of one answer, possibly a wrong one (2vei:
    a confabulated "…Merlin … Malory's Le Morte … Pellinore" answer sent
    "Who threw it back into the lake?" to Pellinore pages; with only the
    subject names the top result was Bedivere). When the user's turns name
    nothing and no name recurs, the latest answer is the only subject
    available, so its names are used.

    `strip` cleans an answer's text (think tags, mind tag) first.
    """
    texts = [(t.get("role"), (t.get("content") or "") if t.get("role") == "user"
              else strip(t.get("content") or "")) for t in turns
             if isinstance(t, dict) and t.get("role") in ("user", "assistant")]
    turn_names = [{_name_key(w) for w in proper_nouns(text).split()} for _, text in texts]
    seen_in = {}
    for names in turn_names:
        for n in names:
            seen_in[n] = seen_in.get(n, 0) + 1
    user_named = any(names for (role, _), names in zip(texts, turn_names) if role == "user")
    context: List[str] = []
    recurring_any = False
    for (role, text), names in zip(texts, turn_names):
        if role == "user":
            context.append(text)
            continue
        keep = [w for w in proper_nouns(text).split() if seen_in.get(_name_key(w), 0) >= 2]
        recurring_any = recurring_any or bool(keep)
        context.append(" ".join(keep))
    if not user_named and not recurring_any:
        for i in range(len(texts) - 1, -1, -1):
            if texts[i][0] == "assistant":
                context[i] = proper_nouns(texts[i][1])
                break
    return context


def followup_query(question: str, earlier_turns: List[str], max_chars: int = 120) -> str:
    """The follow-up question as asked, plus the subject words from the turns
    before it: "Where did he get the sword? King Arthur's Excalibur". A keyword
    bag alone drops "where … get" and finds pages that never say where.
    gaia-mcp's search takes 120 chars, so the subject words fill what's left."""
    question = " ".join((question or "").split())
    asked = {w.lower() for w in re.findall(r"[\w'-]+", question)}
    extra = [w for w in conversation_query(earlier_turns, max_chars=max_chars).split()
             if w.lower() not in asked]
    query = question
    for w in extra:
        if len(query) + len(w) + 1 > max_chars:
            break
        query = f"{query} {w}".strip()
    return query


# Questions about the user ("What is my favorite color?") are answered by the
# conversation, not by anything she looked up. ecnc smoke test 16: an earlier
# hedge-triggered web search for that question was kept in lookup memory, so
# the next ask counted as "looked up before" (6afh), searched the web again,
# and the results crowded out "my favorite color is cerulean" said a turn ago.
# First person as owner or subject only: "tell me" / "show us" are how
# knowledge questions are asked ("Can you tell me the name of King Arthur's
# sword?"), not questions about the user.
_ABOUT_THE_USER_RE = re.compile(r"\b(my|mine|i|i'm|i've|i'd|myself|our|ours|we)\b", re.IGNORECASE)


def _about_the_user(question: str) -> bool:
    return bool(_ABOUT_THE_USER_RE.search(question or ""))


def recall_answer(question: str) -> Optional[GroundingContext]:
    """Grounding for turns the router otherwise skips (intent 'chat' covers
    plenty of factual questions), if she looked much the same question up
    before. Returns None otherwise, so chitchat stays ungrounded and doesn't
    register as a knowledge gap.
      - memory confirmed for this question (_strong_memory): memory only.
      - asked before but not confirmed (6afh): it's a knowledge question
        her memory hasn't answered yet — search again, memory after.
    """
    from gaia_core.utils.prompt_builder import is_check_in
    from gaia_core.memory.conversation_cfr import is_continuation
    if _about_the_user(question) or is_check_in(question):
        logger.debug("KnowledgeRouter: %r is about the user; lookup memory skipped", question[:80])
        return None
    if is_continuation(question):
        logger.info("KnowledgeRouter: %r continues the conversation; lookup memory skipped (93av)",
                    question[:80])
        return None
    t0 = time.time()
    memory = _query_lookup_memory(question)
    if _strong_memory(memory):
        ctx = GroundingContext(results=[r for r in memory if not r.stale],
                               sources_queried=["memory"], query=question)
        ctx.elapsed_ms = (time.time() - t0) * 1000
        logger.info("KnowledgeRouter: %r answered from %d remembered lookup(s) (question match %.2f)",
                    question[:80], len(ctx.results), max(r.question_match for r in memory))
        return ctx
    if not _asked_before(memory):
        return None
    ctx = GroundingContext(query=question)
    try:
        ctx.results.extend(_query_web(question, max_results=3, snippet_chars=500))
        ctx.sources_queried.append("web")
    except Exception:
        logger.debug("Re-lookup of an unconfirmed memory failed", exc_info=True)
    ctx.results.extend(memory)
    ctx.sources_queried.append("memory")
    ctx.elapsed_ms = (time.time() - t0) * 1000
    logger.info("KnowledgeRouter: %r was looked up before but never confirmed; searched again "
                "(%d web + %d remembered)", question[:80], len(ctx.results) - len(memory), len(memory))
    return ctx


def _who(session_id: str) -> str:
    """The name on a past conversation, if she knows it (751u)."""
    try:
        from gaia_common.utils.people import PeopleRegistry, called
        person = PeopleRegistry().for_session(session_id)
        return called(person) or "the person there"
    except Exception:
        return "the person there"


def _belongs_to(session_id: str, topic: str) -> bool:
    """Whether a past conversation was with the person a topic names."""
    try:
        from gaia_common.utils.people import PeopleRegistry
        person = PeopleRegistry().for_session(session_id)
    except Exception:
        return False
    from gaia_common.utils.people import answers_to
    return bool(person) and bool({n.lower() for n in answers_to(person)} & set(topic.lower().split()))


def _people_named(topic: str) -> List[Dict[str, Any]]:
    """The people she knows whom a topic names ("Wednesday Andy Web Chat" → Andy)."""
    try:
        from gaia_common.utils.people import PeopleRegistry
        registry = PeopleRegistry()
    except Exception:
        return []
    words = (topic or "").split()
    found, seen = [], set()
    for n in (2, 1):
        for i in range(len(words) - n + 1):
            for person in registry.find_by_name(" ".join(words[i:i + n])):
                if person.get("id") not in seen:
                    seen.add(person.get("id"))
                    found.append(person)
    return found


def _elsewhere(memory, session_id: str, topic: str, question: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Exchanges from her other conversations about `topic`, best first.

    2026-11-11: asked "you spoke with Andy through the Web Chat on Mission
    Control — do you remember?", recall matched the five words of how the
    question put it, not the conversation: what came back was the night
    before's telling of the same thing, with her made-up "I do recall that
    conversation now", and she said it again as her memory. So a known
    person's own conversation with her comes first, and a past telling of
    this same question (most of its words) is not the event it asks about."""
    from gaia_common.utils.lookup_memory import content_terms
    asked = content_terms(question)

    def _echo(h: Dict[str, Any]) -> bool:
        said = content_terms(h.get("user") or "")
        return bool(asked) and len(asked & said) / len(asked) >= 0.5

    picked: List[Dict[str, Any]] = []
    for person in _people_named(topic):
        theirs = {a.get("id") for a in person.get("accounts", []) if a.get("kind") == "session"}
        from gaia_common.utils.people import called
        for name in [n for n in [called(person)] if n]:
            for h in memory.recall_elsewhere(session_id, name, top_k=8):
                if h.get("session_id") in theirs and not _echo(h):
                    picked.append(h)
                    break
    for h in memory.recall_elsewhere(session_id, topic, top_k=top_k + 4):
        if len(picked) >= top_k:
            break
        if not _echo(h) and h not in picked:
            picked.append(h)
    return picked[:top_k]


_ASKS_WHEN_RE = re.compile(r"\b(last (?:week|time|night|month)|yesterday|earlier|before|"
                           r"recently|lately|the other day|this week|past (?:few )?days)\b", re.I)


def _askers_other_sessions(session_id: str, memory) -> List[str]:
    """The asker's own other conversations, newest first (8wom.6).

    Who is asking comes from the transport (told_facts.speaker, set per turn),
    never from a name they give: a web session linked because someone "said
    so" is a claim, and following it would hand Azrael's DMs to anyone who
    says they're him. A Discord user gets their DMs; Azrael (his Discord id,
    or the web dashboard, which is his) also gets his web sessions, except any
    the registry gives to someone else (Andy's, before the dashboard was his
    alone). Shared channels are left out: their records don't say who spoke."""
    try:
        from gaia_core.models.turn_context import speaker_for
        who = speaker_for(session_id) or {}
    except Exception:
        return []
    found: List[str] = []
    sid = str(who.get("id") or "")
    if sid.startswith("discord:"):
        found.append(f"discord_dm_{sid.split(':', 1)[1]}")
    if who.get("operator"):
        op_id = os.environ.get("GAIA_OPERATOR_DISCORD_ID", "").strip()
        if op_id:
            found.append(f"discord_dm_{op_id}")
        op_name = os.environ.get("GAIA_OPERATOR_NAME", "Azrael").casefold()
        try:
            from gaia_common.utils.people import PeopleRegistry, answers_to
            registry = PeopleRegistry()
        except Exception:
            registry = None
        for path in sorted(memory.root.glob("web_*.jsonl")):
            owner = registry.for_session(path.stem) if registry else None
            if owner and op_name not in {n.casefold() for n in answers_to(owner)}:
                continue
            found.append(path.stem)
    out, seen = [], {session_id}
    for s in found:
        if s not in seen and memory.count(s):
            seen.add(s)
            out.append(s)
    out.sort(key=lambda s: (memory.latest(s, 1) or [{}])[0].get("ts", ""), reverse=True)
    return out


_MONTHS = ("january february march april may june july august september october "
           "november december").split()
_MONTH_RE = "|".join(m[:3] + r"[a-z]*" for m in _MONTHS)
_DAY_RE = re.compile(rf"\b(?:({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b"
                     rf"|(\d{{1,2}})(?:st|nd|rd|th)?\s+of\s+({_MONTH_RE})\b)", re.I)


def _named_day(question: str) -> str:
    """"MM-DD" for a day the question names ("November 23rd", "the 23rd of
    November"), else ""."""
    m = _DAY_RE.search(question or "")
    if not m:
        return ""
    month, day = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
    idx = next((i for i, name in enumerate(_MONTHS) if name.startswith(month[:3].lower())), -1)
    if idx < 0 or not 1 <= int(day) <= 31:
        return ""
    return f"{idx + 1:02d}-{int(day):02d}"


def _recall_day(memory, session_id: str, day: str, visible: set, top_k: int) -> List[GroundingResult]:
    """What was said on a named day, here and in the asker's other
    conversations (8wom.5). Asked "what did we talk about on November 23rd?",
    the topic was "November" and the record gave November's exchanges; she said
    there was nothing for the 23rd. An empty list is the answer for a day with
    nothing in the record."""
    from gaia_common.utils.conversation_memory import ELSEWHERE_PREFIX, channel_of, local_day
    found = []
    for s in [session_id, *_askers_other_sessions(session_id, memory)]:
        for h in memory.latest(s, 100000):
            if local_day(h.get("ts") or "")[5:] == day and (h.get("user") or "").strip() not in visible:
                found.append(h)
    found.sort(key=lambda h: h.get("ts", ""), reverse=True)
    out = []
    for h in found[:top_k]:
        where = ("" if h.get("session_id") == session_id else
                 f"{ELSEWHERE_PREFIX} {channel_of(h.get('session_id', ''))} with this same person, ")
        out.append(GroundingResult(
            source="conversation", trust_tier="own_record",
            content=(f"{where}On {local_day(h.get('ts') or '')}, they said: \"{h.get('user', '')}\""
                     f" — and you replied: \"{(h.get('reply') or '')[:300]}\""),
            title="conversation that day", retrieved_at=h.get("ts", ""), score=1.0, query=day))
    return out


def recall_own_history(question: str, max_chars: int = 3500) -> GroundingContext:
    """Her own past from the primer Azrael approved (8wom.5): the sections the
    question points at. A month gets its section; "lately", "recently" or "the
    last couple of months" the latest two; "who" the people; otherwise the
    latest months. No primer, no results: she says she has no record."""
    from gaia_core.memory.primer import primer_text
    t0 = time.time()
    ctx = GroundingContext(query=question, sources_queried=["history"])
    text = primer_text()
    sections = [s for s in re.split(r"(?m)^## ", text)[1:] if s.strip()]
    if not sections:
        return ctx
    title = lambda s: s.split("\n", 1)[0].strip().lower()   # noqa: E731
    months = [s for s in sections if any(m in title(s) for m in _MONTHS)]
    q = (question or "").lower()
    named = [s for s in months if any(m in q and m in title(s) for m in _MONTHS)]
    if named:
        picked = named
    elif re.search(r"\bwho\b|\bpeople\b", q):
        picked = [s for s in sections if "people" in title(s)]
    else:
        picked = months[-2:]
    for s in picked:
        body = s.strip()
        ctx.results.append(GroundingResult(
            source="history", trust_tier="own_record", content=f"From your history ({body[:max_chars]})",
            title=f"your history: {title(s)}", score=1.0, query=question))
        max_chars -= len(body)
        if max_chars <= 200:
            break
    ctx.elapsed_ms = (time.time() - t0) * 1000
    logger.info("KnowledgeRouter: own history %r → %d section(s)", question[:60], len(ctx.results))
    return ctx


def _asker_is_operator(session_id: str) -> bool:
    """751u: other people's conversations are recalled only for Azrael."""
    try:
        from gaia_core.models.turn_context import speaker_for
        return bool((speaker_for(session_id) or {}).get("operator"))
    except Exception:
        return False


def recall_conversation(session_id: str, question: str,
                        history: Optional[List[Dict[str, Any]]] = None,
                        top_k: int = 3, topic: Optional[str] = None,
                        this_conversation: bool = False, told: bool = False) -> GroundingContext:
    """6qzb: a question about the conversation itself ("What did we talk about
    regarding the memory palace?"), answered from the palace's record of this
    session's past exchanges.

    Exchanges still in `history` (what the prompt already shows) are left
    out. With no topic ("what did we talk about last time?") the latest
    earlier exchanges come back. Results are source="conversation": a record
    of what was said, not evidence of what is true, so prompt_builder renders
    them as past exchanges. An empty result is an answer too — sources_queried
    says the record was searched, and the caller tells her nothing was found.

    02m5: her other conversations are searched too, for anything with a topic,
    and marked as said elsewhere. A name is the topic when one is given, since
    the words around it ("this was Andy my friend") were never in the exchange.
    At most top_k come back, up to two of them from elsewhere.

    jqjb: `this_conversation` (a question that points back at this conversation,
    THIS_CONVERSATION_RECALL): only this session's record, the turns still on
    screen included (the answer shape carries the record, not the screen), for
    `topic` as the caller read it; with no topic, the latest exchanges.
    """
    from gaia_common.utils.conversation_memory import (
        ELSEWHERE_PREFIX, ConversationMemory, channel_of, local_day)
    from gaia_core.cognition.nlu.intent_detection import conversation_topic, names_in_context

    t0 = time.time()
    if topic is None:
        topic = " ".join(names_in_context(question, history)) or conversation_topic(question)
    ctx = GroundingContext(query=topic or question, sources_queried=["conversation"])
    try:
        memory = ConversationMemory()
        if this_conversation:
            from gaia_core.cognition import this_conversation as tc
            latest, search = tc.exchanges_source(session_id, history)
            if tc.asks_for_latest(question):
                # "What were the two questions I asked you?": what they said
                # last, in order; there's no topic to search for.
                hits = list(reversed(latest(tc._how_many(question))))
                topic = ""
            else:
                hits = search(topic, top_k) if topic else []
                if not hits:
                    hits = tc.pointed_exchanges(session_id, question, history, top_k)   # 8pgd
            if not hits and not topic:
                hits = latest(top_k)
            if not hits and told:
                # sj4e: told_here found their words here, but the search wants
                # half the topic's words in one exchange. "Inside the locker
                # there's a ship's logbook. Whose ship was it?" shares two of
                # five with the turn that named the locker, and found nothing.
                hits = tc.told_exchanges(session_id, question, history, top_k)
            for h in hits:
                ctx.results.append(GroundingResult(
                    source="conversation", trust_tier="own_record",
                    content=(f"Earlier in this conversation, on {local_day(h.get('ts') or '')}, they said: "
                             f"\"{h.get('user', '')}\" — and you replied: \"{h.get('reply', '')}\""),
                    title="earlier in this conversation", retrieved_at=h.get("ts", ""),
                    score=float(h.get("score", 0.0) or 0.0), query=topic))
            ctx.elapsed_ms = (time.time() - t0) * 1000
            logger.info("KnowledgeRouter: conversation recall %r in %s (this conversation) → %d exchange(s) in %.0fms",
                        topic or "(latest)", session_id, len(ctx.results), ctx.elapsed_ms)
            return ctx
        visible = {(h.get("content") or "").strip() for h in (history or [])
                   if isinstance(h, dict) and h.get("role") == "user"}
        n = top_k + len(visible)
        day = _named_day(question)
        if day:
            ctx.query = day
            ctx.results.extend(_recall_day(memory, session_id, day, visible, top_k))
            ctx.elapsed_ms = (time.time() - t0) * 1000
            logger.info("KnowledgeRouter: conversation recall of day %s in %s → %d exchange(s)",
                        day, session_id, len(ctx.results))
            return ctx
        hits = memory.recall(session_id, topic, top_k=n) if topic else memory.latest(session_id, n)
        hits =[h for h in hits if (h.get("user") or "").strip() not in visible]
        # 8wom.6: their own past, wherever they said it. Asked in a new channel
        # "what did we work on last week?", this session's record was empty
        # and she said there was nothing, while his DMs held it.
        theirs = _askers_other_sessions(session_id, memory)
        own: List[Dict[str, Any]] = []
        room = top_k - len(hits)
        if theirs and room > 0:
            if topic:
                for s in theirs:
                    own.extend(memory.recall(s, topic, top_k=room))
                own.sort(key=lambda h: (h.get("score", 0), h.get("ts", "")), reverse=True)
            # "What did we work on last week?" names a time, not a subject
            # ("work" matches nothing): their latest exchanges answer it.
            if not own and (not topic or _ASKS_WHEN_RE.search(question or "")):
                for s in theirs:
                    own.extend(memory.latest(s, room))
                own.sort(key=lambda h: h.get("ts", ""), reverse=True)
            own = [h for h in own if (h.get("user") or "").strip() not in visible][:room]
        for h in own:
            ctx.results.append(GroundingResult(
                source="conversation", trust_tier="own_record",
                content=(f"{ELSEWHERE_PREFIX} {channel_of(h.get('session_id', ''))} with this same person, on "
                         f"{local_day(h.get('ts') or '')}, they said: \"{h.get('user', '')}\""
                         f" — and you replied: \"{(h.get('reply') or '')[:300]}\""),
                title="their other conversation", retrieved_at=h.get("ts", ""),
                score=float(h.get("score", 0.0) or 0.0), query=topic))
        top_k -= len(own)
        elsewhere = (_elsewhere(memory, session_id, topic, question, top_k=min(2, top_k))
                     if topic and top_k > 0 and _asker_is_operator(session_id) else [])
        elsewhere = [h for h in elsewhere if h.get("session_id") not in theirs]
        for h in elsewhere:
            # The rest of what they said: asked about Andy, "recite Jabberwockey"
            # doesn't name him, and left out she guessed which poem it was.
            # Only for that person's own conversation: anywhere else it's about
            # something else entirely (Azrael's Arthur questions, asked about Andy).
            others = [t for t in memory.said_in(h.get("session_id", "")) if t != (h.get("user") or "")[:120]
                      ] if _belongs_to(h.get("session_id", ""), topic) else []
            also = ("; also in that conversation they said: " + "; ".join(f'"{t}"' for t in others)
                    if others else "")
            ctx.results.append(GroundingResult(
                source="conversation", trust_tier="own_record",
                content=(f"{ELSEWHERE_PREFIX} {channel_of(h.get('session_id', ''))} on "
                         f"{local_day(h.get('ts') or '')}, {_who(h.get('session_id', ''))} said: \"{h.get('user', '')}\""
                         f" — and you replied: \"{(h.get('reply') or '')[:300]}\"{also}"),
                title="another conversation", retrieved_at=h.get("ts", ""),
                score=float(h.get("score", 0.0) or 0.0), query=topic))
        for h in hits[:top_k - len(elsewhere)]:
            ctx.results.append(GroundingResult(
                source="conversation", trust_tier="own_record",
                content=(f"On {local_day(h.get('ts') or '')}, they said: \"{h.get('user', '')}\""
                         f" — and you replied: \"{h.get('reply', '')}\""),
                title="earlier conversation", retrieved_at=h.get("ts", ""),
                score=float(h.get("score", 0.0) or 0.0), query=topic))
        if not ctx.results and history:
            # 8pgd: "Why did you pick that name?" ('did you pick' reads as a
            # decision made together) about a name she gave two minutes ago:
            # this branch leaves out the turns on screen, found nothing, and
            # she explained her own name. Nothing earlier: this conversation.
            from gaia_core.cognition import this_conversation as tc
            _, _search = tc.exchanges_source(session_id, history)
            here = (_search(topic, top_k) if topic else []) or tc.told_exchanges(
                session_id, question, history, top_k)
            here = here or tc.pointed_exchanges(session_id, question, history, top_k)
            for h in here:
                ctx.results.append(GroundingResult(
                    source="conversation", trust_tier="own_record",
                    content=(f"Earlier in this conversation, on {local_day(h.get('ts') or '')}, they said: "
                             f"\"{h.get('user', '')}\" — and you replied: \"{h.get('reply', '')}\""),
                    title="earlier in this conversation", retrieved_at=h.get("ts", ""),
                    score=float(h.get("score", 0.0) or 0.0), query=topic))
            if here:
                logger.info("KnowledgeRouter: nothing in earlier conversations; %d exchange(s) from this one (8pgd)",
                            len(here))
    except Exception:
        logger.debug("Conversation recall failed", exc_info=True)
    ctx.elapsed_ms = (time.time() - t0) * 1000
    logger.info("KnowledgeRouter: conversation recall %r in %s → %d exchange(s) in %.0fms",
                topic or "(latest)", session_id, len(ctx.results), ctx.elapsed_ms)
    return ctx


def ground_conversation(user_turns: List[str], reason: str = "follow-up",
                        context_turns: Optional[List[str]] = None) -> GroundingContext:
    """Web-ground a turn whose subject lives in the earlier turns.

    With ``context_turns`` the last of ``user_turns`` is searched as asked,
    followed by the subject words of ``context_turns`` (follow-ups). Without,
    the query is a keyword bag over ``user_turns`` (pushback — the earlier
    answer is the thing in dispute, so it isn't searched). The journal and
    palace wings are skipped: they hold her own past answers to this same
    conversation. Lookup memory (0vuz) is not her answers but what sources
    said, so it is used:
      - follow-up: a strong fresh memory answers without a search; weaker
        hits follow the web results.
      - pushback: the remembered lookups are marked for revalidation and the
        web is asked again; memory is only the fallback if the web is empty.
    """
    ctx = GroundingContext()
    if context_turns is not None and user_turns:
        query = followup_query(user_turns[-1], context_turns)
    else:
        query = conversation_query(user_turns)
    if not query:
        return ctx
    ctx.query = query
    pushback = reason.startswith("pushback")
    t0 = time.time()
    memory = _query_lookup_memory(query)
    if pushback and memory:
        _dispute_memory(memory)
    elif _strong_memory(memory):
        ctx.results.extend(memory)
        ctx.sources_queried.append("memory")
        ctx.elapsed_ms = (time.time() - t0) * 1000
        logger.info("KnowledgeRouter: %s grounding %r → answered from %d remembered lookup(s), no search",
                    reason, query, len(memory))
        return ctx
    web: List[GroundingResult] = []
    try:
        # The question was asked of these results specifically; give the
        # model enough of each to find the answer, not just the page lead.
        web = _query_web(query, max_results=3, snippet_chars=500)
        ctx.results.extend(web)
        ctx.sources_queried.append("web")
    except Exception:
        logger.debug("Conversation grounding failed", exc_info=True)
    if memory and (not pushback or not web):
        # Follow-up: remembered context after the fresh results. Pushback
        # with an empty web: the (now stale-marked) memory beats nothing.
        ctx.results.extend(memory)
        ctx.sources_queried.append("memory")
    ctx.elapsed_ms = (time.time() - t0) * 1000
    logger.info("KnowledgeRouter: %s grounding %r → %d web + %d remembered in %.0fms",
                reason, query, len(web), len(ctx.results) - len(web), ctx.elapsed_ms)
    return ctx


def disputed_exchange(history: List[Dict[str, Any]], text: str, lookback: int = 3) -> Tuple[str, str]:
    """The (question, answer) pair a pushback is about, from the last few.

    The most recent answer sharing a content word with the pushback wins,
    else the most recent answer. "Wasn't it Lancelot who threw it back?" after
    a "how are you?" detour is about "…Bedivere threw it back", not the
    health reply; taking the last turn disputed the wrong answer and searched
    "feeling today" (8xr4.25).
    """
    pairs: List[Tuple[str, str]] = []
    question = ""
    for h in history or []:
        if not isinstance(h, dict):
            continue
        content = (h.get("content") or "").strip()
        if h.get("role") == "user":
            question = content
        elif h.get("role") == "assistant" and content:
            pairs.append((question, content))
    if not pairs:
        return "", ""
    words = {w for w in re.findall(r"[\w'-]+", (text or "").lower())
             if w not in _CONVERSATION_QUERY_STOPWORDS and len(w) > 2}
    for q, a in reversed(pairs[-lookback:]):
        if words & set(re.findall(r"[\w'-]+", f"{q} {a}".lower())):
            return q, a
    return pairs[-1]


def ground_pushback(user_turns: List[str]) -> GroundingContext:
    """8xr4.19: web-ground a turn where the user disputes GAIA's last answer.

    Neither tier could judge "Didn't he get it from the lady in the lake?" from
    weights alone — both defended the wizard they'd invented. With one search
    result in front of them they answered correctly every time.
    """
    return ground_conversation(user_turns, reason="pushback")


# ── Post-Response Learning (Skill Write) ──────────────────────────────

def save_learned_knowledge(
    query: str,
    answer: str,
    source: str,
    success: bool,
    domain: str = "general",
):
    """After a successful grounded response, save the knowledge for future retrieval.

    Memento-style skill creation: complex successful interactions become
    reusable knowledge entries in MemPalace.
    """
    if not success or not answer or len(answer) < 20:
        return

    # bza: skip conversational domains. MemPalace was designed for curated
    # long-term knowledge, not chat transcripts. Saving every philosophical
    # reply as "learned knowledge" pollutes future retrievals — confabulated
    # answers (e.g. "Amin Howeidi" being woven into an AGI discussion via
    # bad grounding) get persisted and then re-surfaced by knowledge_router
    # on adjacent queries, forming a confabulation feedback loop. Real
    # knowledge saves should go through explicit knowledge.add tool calls,
    # not implicit transcript persistence.
    _conversational_domains = {
        "chat", "greeting", "identity", "recitation", "time",
        "status", "casual_conversation", "small_talk",
    }
    if domain.lower() in _conversational_domains:
        logger.debug(
            "KnowledgeRouter: skipping MemPalace save — domain '%s' is "
            "conversational (transcripts != knowledge)", domain,
        )
        return

    # Record utility outcome
    record_outcome(domain, source, success)

    # 8wom: her answer is no longer saved to the palace as knowledge. It was
    # her own words filed under technical/operational wings with no source,
    # some wrong ("New England Patriots won Super Bowl LVIII"), and read back
    # as memory. The page she read is kept by lookup memory, with its URL.
