"""
GAIA MCP Web Tools — web_search and web_fetch

Read-only tools that give GAIA access to real, verifiable web sources.
Safety via domain allowlist + rate limits (not SENSITIVE_TOOLS).
"""

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from gaia_common.config import Config

logger = logging.getLogger("GAIA.WebTools")

# ---------------------------------------------------------------------------
# Source Trust Configuration
# ---------------------------------------------------------------------------

class SourceTrustConfig:
    """Tiered domain classification: trusted / reliable / blocked / unknown.

    Loads overrides from gaia_constants.json["WEB_RESEARCH"] if available,
    otherwise falls back to hardcoded defaults.
    """

    _DEFAULT_TRUSTED = [
        "gutenberg.org",
        "poetryfoundation.org",
        "poets.org",
        "britannica.com",
        "wikipedia.org",
        "en.wikisource.org",
        "arxiv.org",
        "docs.python.org",
        "developer.mozilla.org",
        "rust-lang.org",
        "cppreference.com",
        "ocw.mit.edu",
        "mitocw.mit.edu",
    ]

    _DEFAULT_RELIABLE = [
        "github.com",
        "stackoverflow.com",
        "stackexchange.com",
        "bbc.com",
        "reuters.com",
        "apnews.com",
        "nature.com",
        "science.org",
        "ncbi.nlm.nih.gov",
    ]

    # Hosts an allowed site may redirect a fetch to (a shared Google file's
    # export, a GitHub raw file), without being fetchable directly
    _DEFAULT_REDIRECT_TARGETS = [
        "googleusercontent.com",
        "githubusercontent.com",
    ]

    _DEFAULT_BLOCKED = [
        "reddit.com",
        "4chan.org",
        "twitter.com",
        "x.com",
        "facebook.com",
        "tiktok.com",
        "instagram.com",
    ]

    _DEFAULT_CONTENT_TYPE_SOURCES = {
        "poem": ["gutenberg.org", "poetryfoundation.org", "poets.org", "en.wikisource.org"],
        "facts": ["britannica.com", "wikipedia.org"],
        "code": ["github.com", "docs.python.org", "developer.mozilla.org", "stackoverflow.com"],
        "science": ["arxiv.org", "nature.com", "science.org", "ncbi.nlm.nih.gov"],
        "news": ["bbc.com", "reuters.com", "apnews.com"],
    }

    def __init__(self, config_override: Optional[Dict] = None):
        cfg = config_override or {}
        self.trusted: List[str] = cfg.get("trusted_domains", self._DEFAULT_TRUSTED)
        self.reliable: List[str] = cfg.get("reliable_domains", self._DEFAULT_RELIABLE)
        self.blocked: List[str] = cfg.get("blocked_domains", self._DEFAULT_BLOCKED)
        self.content_type_sources: Dict[str, List[str]] = cfg.get(
            "content_type_sources", self._DEFAULT_CONTENT_TYPE_SOURCES
        )
        self.redirect_targets: List[str] = cfg.get(
            "redirect_target_domains", self._DEFAULT_REDIRECT_TARGETS
        )
        # Build a flat allowlist (trusted + reliable) for fetch gating
        self._allowlist = set(self.trusted) | set(self.reliable)

    # ---- public helpers ----

    def tier_for_domain(self, domain: str) -> str:
        """Return 'trusted', 'reliable', 'blocked', or 'unknown'."""
        base = self._base_domain(domain)
        if base in self.trusted or domain in self.trusted:
            return "trusted"
        if base in self.reliable or domain in self.reliable:
            return "reliable"
        if base in self.blocked or domain in self.blocked:
            return "blocked"
        return "unknown"

    def is_allowed(self, domain: str) -> bool:
        """True if domain is trusted or reliable (fetchable)."""
        base = self._base_domain(domain)
        return base in self._allowlist or domain in self._allowlist

    def is_blocked(self, domain: str) -> bool:
        base = self._base_domain(domain)
        return base in self.blocked or domain in self.blocked

    def is_redirect_target(self, domain: str) -> bool:
        """True if a fetch from an allowed site may be redirected here."""
        base = self._base_domain(domain)
        return self.is_allowed(domain) or base in self.redirect_targets or domain in self.redirect_targets

    def domains_for_content_type(self, content_type: str) -> List[str]:
        return self.content_type_sources.get(content_type, [])

    # ---- internals ----

    @staticmethod
    def _base_domain(domain: str) -> str:
        """Strip subdomains: 'en.wikipedia.org' → 'wikipedia.org'."""
        parts = domain.lower().split(".")
        if len(parts) > 2:
            return ".".join(parts[-2:])
        return domain.lower()


# ---------------------------------------------------------------------------
# Rate Limiter (in-memory sliding window)
# ---------------------------------------------------------------------------

class _RateLimiter:
    """Simple per-tool sliding-window rate limiter.

    Resets on container restart (in-memory only — no Redis needed).
    """

    def __init__(self, max_calls: int, window_seconds: int):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._timestamps: List[float] = []

    def allow(self) -> bool:
        now = time.time()
        cutoff = now - self.window_seconds
        self._timestamps = [t for t in self._timestamps if t > cutoff]
        if len(self._timestamps) >= self.max_calls:
            return False
        self._timestamps.append(now)
        return True

    @property
    def remaining(self) -> int:
        now = time.time()
        cutoff = now - self.window_seconds
        active = [t for t in self._timestamps if t > cutoff]
        return max(0, self.max_calls - len(active))


# ---------------------------------------------------------------------------
# Module-level singletons (lazy init)
# ---------------------------------------------------------------------------

_trust_config: Optional[SourceTrustConfig] = None
_search_limiter: Optional[_RateLimiter] = None
_fetch_limiter: Optional[_RateLimiter] = None


_approved_mtime = 0.0


def _get_config() -> Tuple[SourceTrustConfig, _RateLimiter, _RateLimiter]:
    global _trust_config, _search_limiter, _fetch_limiter, _approved_mtime
    try:
        mtime = _approved_path().stat().st_mtime
    except OSError:
        mtime = 0.0
    if mtime != _approved_mtime:
        # a site approved since (in this or another process): re-read the list
        _approved_mtime = mtime
        _trust_config = None
    if _trust_config is None:
        try:
            cfg = Config()
            web_cfg = cfg.constants.get("WEB_RESEARCH", {})
        except Exception:
            web_cfg = {}

        _trust_config = SourceTrustConfig(web_cfg)
        # sites Azrael approved for her since (web_trust_domain)
        for d in approved_domains():
            if d not in _trust_config.trusted:
                _trust_config.trusted.append(d)
            _trust_config._allowlist.add(d)

        rate = web_cfg.get("rate_limits", {})
        _search_limiter = _RateLimiter(
            max_calls=rate.get("search_per_hour", 100),
            window_seconds=3600,
        )
        _fetch_limiter = _RateLimiter(
            max_calls=rate.get("fetch_per_hour", 50),
            window_seconds=3600,
        )
    return _trust_config, _search_limiter, _fetch_limiter


# ---------------------------------------------------------------------------
# Sites she asked to trust, approved by Azrael (2026-11-20)
# ---------------------------------------------------------------------------

_DOMAIN_RE = re.compile(r"^(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def _approved_path() -> Path:
    return Path(os.environ.get("SHARED_DIR", "/shared")) / "web" / "trusted_added.json"


def trusted_sites_mode() -> str:
    """TRUSTED_SITES_MODE: enforce reads only the sites signed when they were
    approved; log (default) still reads unsigned ones and logs each."""
    mode = os.environ.get("TRUSTED_SITES_MODE", "log").strip().lower()
    return mode if mode in ("log", "enforce") else "log"


def _entry_sig(domain: str, approved_at: str, key: bytes) -> str:
    import hashlib
    import hmac
    msg = json.dumps({"domain": domain, "approved_at": approved_at}, sort_keys=True).encode()
    return hmac.new(key, b"trusted-site\0" + msg, hashlib.sha256).hexdigest()


def _pin_key() -> Optional[bytes]:
    """gaia-mcp's own signing key (the authority pin's), or None."""
    try:
        from gaia_mcp.authority_pin import _key
        return _key()
    except Exception:
        return None


def approved_domains() -> List[str]:
    """Sites approved through web_trust_domain. Each entry carries a signature
    made with gaia-mcp's pin key when it was approved; an entry whose
    signature is missing or wrong is not read in enforce mode."""
    try:
        entries = json.loads(_approved_path().read_text()).get("domains", [])
    except (OSError, ValueError, AttributeError):
        return []
    key = _pin_key()
    enforce = trusted_sites_mode() == "enforce"
    out: List[str] = []
    import hmac
    for e in entries if isinstance(entries, list) else []:
        try:
            domain = str(e["domain"])
        except (KeyError, TypeError):
            continue
        sig = e.get("sig") if isinstance(e, dict) else None
        good = bool(key and isinstance(sig, str)
                    and hmac.compare_digest(sig, _entry_sig(domain, str(e.get("approved_at", "")), key)))
        if not good:
            if enforce:
                logger.warning("web: trusted site %s ignored: its approval isn't signed", domain)
                continue
            logger.warning("harden-log: TRUSTED_SITES_MODE would ignore %s (approval not signed); "
                           "caller=web_tools route=trusted_added.json", domain)
        out.append(domain)
    return out


def trust_domain_problem(params: dict) -> Optional[str]:
    """Why a request to trust this domain can't be granted, or None. Checked
    before Azrael is asked (an approval that can't run wastes his code)."""
    domain = (params.get("domain") or "").strip().lower()
    domain = re.sub(r"^https?://", "", domain).split("/")[0].split(":")[0]
    if domain.startswith("www."):
        domain = domain[4:]
    if not _DOMAIN_RE.match(domain):
        return f"'{params.get('domain')}' isn't a domain name."
    trust, _, _ = _get_config()
    if trust.is_blocked(domain):
        return f"{domain} is on the blocked list."
    if trust.is_allowed(domain):
        return f"{domain} is already a site you can read."
    return None


def web_trust_domain(params: dict) -> dict:
    """Add a site to the ones she may read. Runs only once approved."""
    global _trust_config
    problem = trust_domain_problem(params)
    if problem:
        return {"ok": False, "error": problem}
    domain = re.sub(r"^https?://", "", params["domain"].strip().lower()).split("/")[0].split(":")[0]
    domain = domain[4:] if domain.startswith("www.") else domain
    path = _approved_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {"domains": []}
    approved_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry = {"domain": domain, "reason": (params.get("reason") or "").strip() or "asked for in conversation",
             "approved_at": approved_at}
    key = _pin_key()
    if key:
        entry["sig"] = _entry_sig(domain, approved_at, key)
    else:
        logger.error("web: %s approved but not signed: gaia_mcp_pin_key isn't mounted", domain)
    data["domains"].append(entry)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)
    _trust_config = None            # re-read with the new site on the next call
    logger.info("web: %s added to trusted sites (%s)", domain, params.get("reason", "")[:120])
    return {"ok": True, "domain": domain, "message": f"{domain} is now a site you can read."}


# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------

def _remember_lookup(params: dict, query: str, results: List[dict], kind: str) -> None:
    """0vuz: keep what was just looked up in the palace's lookup memory,
    verbatim and with provenance, so GAIA can recall and cite it later
    without searching again. Best-effort — a memory failure is logged and
    never fails the lookup itself. Callers can opt out with remember=False
    (e.g. health probes)."""
    if params.get("remember") is False or not results:
        return
    try:
        from gaia_mcp.tools import _get_palace  # lazy: tools imports this module
        from gaia_common.utils.untrusted import defuse_obj
        _get_palace().lookups.remember(query, defuse_obj(results), kind=kind)   # wuns
    except Exception as e:
        logger.warning("web %s: could not remember lookup for %r: %s", kind, query[:80], e)


def web_search(params: dict) -> dict:
    """Search the web via DuckDuckGo and return annotated results.

    Params:
        query (str, required): Search query.
        content_type (str, optional): Hint like 'poem', 'facts', 'code', 'science', 'news'.
            Automatically adds site: clauses for relevant domains.
        domain_filter (str, optional): Explicit domain to restrict results to.
        max_results (int, optional): Number of results (default 5, max 10).
        recent (str, optional): 'd', 'w', 'm' or 'y': news from the last day,
            week, month or year, dated. "Latest news on fusion energy" searched
            plain "fusion energy" and she answered from Wikipedia's "As of 2025".

    Returns dict with keys: ok, results (list of dicts), query, filtered_count.
    """
    query = (params.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")

    # Security: reject queries that leak internal system state to external search
    _internal_markers = [
        "gaia-core", "gaia-mcp", "gaia-prime", "gaia-web", "gaia-study",
        "gaia-orchestrator", "gaia-doctor", "gaia-monkey", "gaia-audio",
        "restart loop", "recursive restart", "system repair", "root cause",
        "traceback", "stack trace", "stderr", "engine-manager",
        "/shared/", "/knowledge/", "/models/", "docker exec",
        "HTTP/1.1\" 200", "HTTP/1.1\" 500",
    ]
    _query_lower = query.lower()
    if any(marker.lower() in _query_lower for marker in _internal_markers):
        logger.warning("web_search: BLOCKED — query contains internal system state: %s", query[:100])
        return {
            "ok": False,
            "error": "Query contains internal system information that should not be sent to external search engines.",
            "blocked_reason": "internal_state_leak",
        }

    # Sanity: reject excessively long queries (likely dumped logs)
    if len(query) > 500:
        logger.warning("web_search: query too long (%d chars), truncating", len(query))
        query = query[:200]

    content_type = params.get("content_type")
    domain_filter = params.get("domain_filter")
    max_results = min(int(params.get("max_results", 5)), 10)

    trust, search_lim, _ = _get_config()

    if not search_lim.allow():
        return {
            "ok": False,
            "error": "Rate limit exceeded for web_search. Try again later.",
            "remaining": search_lim.remaining,
        }

    # Build the effective query with site: clauses
    effective_query = query
    if domain_filter:
        effective_query = f"site:{domain_filter} {query}"
    elif content_type:
        domains = trust.domains_for_content_type(content_type)
        if domains:
            site_clause = " OR ".join(f"site:{d}" for d in domains[:4])
            effective_query = f"({site_clause}) {query}"

    recent = str(params.get("recent") or "").strip().lower()[:1]
    raw_results = _ddg_news(effective_query, max_results, recent) if recent in _TIMELIMITS else []
    if not raw_results:
        # Try duckduckgo_search library first, then fallback to Instant Answer API
        raw_results = _ddg_search(effective_query, max_results)

    # Filter out blocked domains and annotate with trust tier
    results = []
    filtered_count = 0
    for r in raw_results:
        url = r.get("href") or r.get("url", "")
        domain = _domain_from_url(url)
        if trust.is_blocked(domain):
            filtered_count += 1
            continue
        snippet = mark_upcoming(r.get("body") or r.get("snippet", ""))
        if r.get("date"):   # news: when, and who said it, read with the words
            snippet = f"{str(r['date'])[:10]}, {r.get('source') or domain}: {snippet}"
        results.append({
            "title": r.get("title", ""),
            "url": url,
            "snippet": snippet,
            "domain": domain,
            "trust_tier": trust.tier_for_domain(domain),
        })

    # Remembered under the question as asked, not the site:-decorated query.
    _remember_lookup(params, query, results[:max_results], "search")

    return {
        "ok": True,
        "query": effective_query,
        "results": results[:max_results],
        "result_count": len(results[:max_results]),
        "filtered_count": filtered_count,
    }


_ddgs_patched = False


def _patch_ddgs_text_joining() -> None:
    """Fix ddgs gluing words together in every result snippet.

    ddgs (9.x) BaseSearchEngine.extract_results strips each HTML text node
    and joins them with "", so the engine's <b>highlighted</b> query terms
    lose the spaces around them: "<b>Excalibur</b> is the sword of <b>King
    Arthur</b>" came back "Excaliburis the sword ofKingArthur". Every web
    result GAIA read looked like that, and lookup memory (0vuz) couldn't
    match "Arthur" or "Excalibur" in it. The text nodes already carry their
    own spaces, so join them raw and collapse whitespace instead.
    Best-effort: if ddgs changes shape, searches still run unpatched.
    """
    global _ddgs_patched
    if _ddgs_patched:
        return
    _ddgs_patched = True
    try:
        from ddgs.base import BaseSearchEngine

        def extract_results(self, html_text):
            html_text = self.pre_process_html(html_text)
            tree = self.extract_tree(html_text)
            results = []
            for item in tree.xpath(self.items_xpath):
                result = self.result_type()
                for key, value in self.elements_xpath.items():
                    result.__setattr__(key, " ".join("".join(item.xpath(value)).split()))
                results.append(result)
            return results

        BaseSearchEngine.extract_results = extract_results
        logger.info("web_search: patched ddgs snippet text joining (words were glued at highlights)")
    except Exception as e:
        logger.warning("web_search: could not patch ddgs text joining; snippets may have glued words: %s", e)


def _absolute_results(results) -> List[dict]:
    """Only results whose link can actually be fetched."""
    return [r for r in results if (r.get("href") or r.get("url") or "").startswith(("http://", "https://"))]


_TIMELIMITS = ("d", "w", "m", "y")

_MONTHS = {m: i for i, names in enumerate((
    ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",), ("jun", "june"),
    ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"), ("oct", "october"),
    ("nov", "november"), ("dec", "december")), 1) for m in names}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
# "November 13", "Nov. 13, 2026", "13 November 2026", "2026-11-13"
_DATE_RE = re.compile(
    rf"\b(?:(?P<m1>{_MON})\.?\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<y1>\d{{4}}))?"
    rf"|(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m2>{_MON})\.?(?:,?\s+(?P<y2>\d{{4}}))?"
    rf"|(?P<y3>\d{{4}})-(?P<m3>\d{{2}})-(?P<d3>\d{{2}}))\b", re.IGNORECASE)


def mark_upcoming(text: str, today=None) -> str:
    """Dates after today marked "(upcoming)". Read "SpaceX will attempt a
    double catch on November 13", she said on the 11th that it "attempted"
    one (sn26). A date with no year is taken as this year."""
    import datetime as _dt
    today = today or _dt.date.today()

    def _mark(m):
        try:
            if m.group("y3"):
                when = _dt.date(int(m.group("y3")), int(m.group("m3")), int(m.group("d3")))
            else:
                month = _MONTHS[(m.group("m1") or m.group("m2")).lower()]
                day = int(m.group("d1") or m.group("d2"))
                when = _dt.date(int(m.group("y1") or m.group("y2") or today.year), month, day)
        except (ValueError, KeyError):
            return m.group(0)
        return f"{m.group(0)} (upcoming)" if when > today else m.group(0)

    return _DATE_RE.sub(_mark, text or "")


def _ddg_news(query: str, max_results: int, timelimit: str) -> List[dict]:
    """Dated news articles, newest first; empty if the news search fails."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            found = _absolute_results(ddgs.news(query, max_results=max_results, timelimit=timelimit))
        return sorted(found, key=lambda r: str(r.get("date") or ""), reverse=True)
    except Exception as e:
        logger.warning("ddgs news search failed (%s); plain search instead", e)
        return []


# 1pzf: the engines to ask, one at a time, when ddgs's "auto" finds nothing.
# Every name must be a ddgs text engine: ddgs 9.x warns about a name it
# lacks and, when none is left, quietly runs "auto" again. The old default
# "bing,google" named two engines ddgs 9.16 doesn't have, so the fallback
# never ran (Dec 2 - Dec 23). Not measured yet: general web engines, since
# "auto" asks Wikipedia and Grokipedia first and finds nothing for most
# questions that aren't encyclopedia entries.
DEFAULT_FALLBACK_BACKENDS = "duckduckgo,startpage,brave"
_DDGS_META_BACKENDS = frozenset({"auto", "all"})
_warned_backend_specs: set = set()


def _ddgs_text_backends() -> Optional[frozenset]:
    """The text engines the installed ddgs has; None if it can't say."""
    try:
        from ddgs.engines import ENGINES
        return frozenset(ENGINES["text"])
    except Exception:
        return None


def resolve_backends(spec: str, available: Optional[frozenset], strict: bool = False) -> List[str]:
    """The names in a comma list that ddgs has. Unknown names are a
    ValueError when strict, otherwise logged and dropped, never passed on
    for ddgs to swap for random engines."""
    names = [n.strip() for n in (spec or "").split(",") if n.strip()]
    if available is None:
        return names
    known = available | _DDGS_META_BACKENDS
    unknown = [n for n in names if n not in known]
    if unknown:
        msg = (f"web_search: backends {', '.join(unknown)} are not in the installed ddgs "
               f"(it has: {', '.join(sorted(available))})")
        if strict:
            raise ValueError(msg)
        if spec not in _warned_backend_specs:
            _warned_backend_specs.add(spec)
            logger.warning("%s; skipping them", msg)
    return [n for n in names if n in known]


def _record_serving_engines(ddgs, served: List[str]) -> None:
    """Note in `served` each engine of this DDGS that returns results.
    Best-effort: ddgs keeps which engine answered to itself."""
    get_engines = getattr(ddgs, "_get_engines", None)
    if not callable(get_engines):
        return

    def _get_engines(*args, **kwargs):
        engines = get_engines(*args, **kwargs)
        for engine in engines:
            if getattr(engine, "_gaia_recorded", False):
                continue
            search = engine.search
            name = getattr(engine, "name", type(engine).__name__)

            def _search(*a, _search=search, _name=name, **k):
                found = _search(*a, **k)
                if found:
                    served.append(_name)
                return found

            try:
                engine.search = _search
                engine._gaia_recorded = True
            except Exception:
                pass
        return engines

    try:
        ddgs._get_engines = _get_engines
    except Exception:
        pass


def _ddgs_text(query: str, max_results: int, backend: str = "auto") -> List[dict]:
    """One ddgs text search, logging which engine served it."""
    from ddgs import DDGS
    served: List[str] = []
    with DDGS() as ddgs:
        _record_serving_engines(ddgs, served)
        results = _absolute_results(ddgs.text(query, max_results=max_results, backend=backend))
    if backend in _DDGS_META_BACKENDS:
        source = ",".join(dict.fromkeys(served)) or "unknown"
    else:
        source = backend
    if results:
        logger.info("web_search: %d results from %s (asked %s)", len(results), source, backend)
    else:
        logger.info("web_search: nothing usable from %s", backend)
    return results


def _ddg_search(query: str, max_results: int) -> List[dict]:
    """Search DuckDuckGo using the library, falling back to Instant Answer API."""
    # Try ddgs library first (renamed from duckduckgo_search)
    _patch_ddgs_text_joining()
    try:
        # ddgs picks engines at random; its Google results can be relative
        # redirects ("/url?opi=...") that nothing can fetch. Ask once more
        # rather than hand those on (yx93).
        for _ in range(2):
            results = _ddgs_text(query, max_results)
            if results:
                return results
    except ImportError:
        logger.info("ddgs library not available, trying duckduckgo_search fallback")
    except Exception as e:
        logger.warning("ddgs search failed: %s", e)

    # wdzh: ddgs's "auto" picks engines at random, and most of them answer
    # nothing (2026-12-02: 7 of 10 empty or rate-limited; 19 of 29 searches
    # failed). "What is the boiling point of tungsten?" found nothing that
    # way and she answered without it. The same query on the engines that
    # work, one at a time, so the log says which one answered.
    spec = os.environ.get("WEB_SEARCH_FALLBACK_BACKENDS", DEFAULT_FALLBACK_BACKENDS).strip()
    for backend in resolve_backends(spec, _ddgs_text_backends()):
        try:
            results = _ddgs_text(query, max_results, backend=backend)
            if results:
                logger.info("web_search: found %d on %s after the random engines found none",
                            len(results), backend)
                return results
        except ImportError:
            break
        except Exception as e:
            logger.warning("ddgs search on %s failed: %s", backend, e)

    # Try legacy duckduckgo_search library
    try:
        from duckduckgo_search import DDGS  # type: ignore[assignment]
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if results:
            return results
    except ImportError:
        logger.info("duckduckgo_search library not available, trying API fallback")
    except Exception as e:
        logger.warning("duckduckgo_search failed: %s", e)

    # Fallback: DDG Instant Answer API (limited but zero-dependency)
    try:
        import requests
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_redirect": "1"},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for topic in data.get("RelatedTopics", []):
            if "FirstURL" in topic:
                results.append({
                    "title": topic.get("Text", "")[:120],
                    "href": topic.get("FirstURL", ""),
                    "body": topic.get("Text", ""),
                })
        if data.get("AbstractURL"):
            results.insert(0, {
                "title": data.get("Heading", ""),
                "href": data.get("AbstractURL", ""),
                "body": data.get("AbstractText", ""),
            })
        return results[:max_results]
    except Exception as e:
        logger.warning("DDG API fallback failed: %s", e)
        return []


# ---------------------------------------------------------------------------
# web_fetch
# ---------------------------------------------------------------------------

_MAX_CONTENT_BYTES = 500 * 1024  # 500KB
_MAX_PDF_BYTES = 60 * 1024 * 1024   # a scanned reference book runs 30+ MB
_LONG_DOC_CHARS = 60000             # longer documents are kept on disk and read in parts


def _pdf_text(data: bytes, timeout: int = 60) -> str:
    """The text of a PDF, via pdftotext (poppler-utils); "" when it can't."""
    import subprocess
    import tempfile
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
            f.write(data)
            f.flush()
            out = subprocess.run(["pdftotext", "-layout", f.name, "-"], capture_output=True, timeout=max(timeout, 240))
        text = out.stdout.decode("utf-8", errors="replace")
    except Exception as e:  # missing tool, timeout, broken file
        logger.warning("web_fetch: PDF text extraction failed: %s", e)
        return ""
    # keep the form feeds between pages (page numbers for find=)
    text = "\f".join("\n".join(ln.rstrip() for ln in page.splitlines()) for page in text.split("\f"))
    return text.strip() if len(text.split()) > 30 else ""


def _docs_dir() -> Path:
    return Path(os.environ.get("SHARED_DIR", "/shared")) / "web" / "docs"


def _long_document(url: str, title: str, text: str, find: str) -> str:
    """A long document: kept whole on disk; the reply is its opening, or the
    pages that hold `find`, with page numbers."""
    import hashlib
    d = _docs_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / (hashlib.sha1(url.encode()).hexdigest()[:12] + ".txt")).write_text(text, encoding="utf-8")
    pages = text.split("\f")
    if find:
        words = [w for w in re.findall(r"[A-Za-z0-9.,-]+", find.lower()) if len(w) > 1]
        pairs = [f"{a} {b}" for a, b in zip(words, words[1:])]
        scored = []
        for i, pg in enumerate(pages, 1):
            low = re.sub(r"\s+", " ", pg.lower())
            # the words in order count most ("problem 1", "fillet weld"), then each word
            hits = 100 * low.count(" ".join(words)) + 10 * sum(low.count(p) for p in pairs) + \
                sum(low.count(w) for w in words)
            if hits and (all(w in low for w in words[:3]) or any(p in low for p in pairs)):
                scored.append((hits, i, pg))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return (f"{title}: {len(pages)} pages. Nothing on any page matches '{find}'. "
                    "(Scanned text can misspell words; try fewer or different words.)")
        # best match first (the reader shows the first one)
        parts = [f"--- page {i} ---\n{pg.strip()[:3500]}" for _, i, pg in scored[:4]]
        return f"{title}: {len(pages)} pages; the pages that match '{find}':\n\n" + "\n\n".join(parts)
    head = "\n".join(p.strip() for p in pages[:6])[:6000]
    return (f"{title}: {len(pages)} pages, too long to read at once. To read a part, fetch this same link "
            f"again with find=<words> (a problem number, a figure, a heading).\n\nThe opening:\n{head}")
_FETCH_TIMEOUT = 15  # seconds


class _FetchRefused(Exception):
    """A hop of a fetch went somewhere it may not."""


def _guarded_get(url: str, trust, **kwargs):
    """requests.get that follows redirects itself: every hop must be a public
    address, not a blocked site, and (after the first) an allowed site or a
    redirect target of one."""
    import requests
    from urllib.parse import urljoin
    from gaia_mcp import egress_guard

    for hop in range(egress_guard.MAX_REDIRECTS + 1):
        try:
            host = egress_guard.check_url(url)
        except ValueError as e:
            raise _FetchRefused(str(e))
        if trust.is_blocked(host):
            raise _FetchRefused(f"redirected to a blocked site ({host})")
        if hop and not trust.is_redirect_target(host):
            raise _FetchRefused(f"redirected to a site not in the allowlist ({host})")
        resp = requests.get(url, allow_redirects=False, **kwargs)
        location = (getattr(resp, "headers", None) or {}).get("Location") \
            if getattr(resp, "is_redirect", False) else None
        if not location:
            return resp
        url = urljoin(getattr(resp, "url", "") or url, location)
    raise _FetchRefused(f"more than {egress_guard.MAX_REDIRECTS} redirects")


_GDOC_RE = re.compile(r"^https?://docs\.google\.com/(document|spreadsheets|presentation)/d/([A-Za-z0-9_-]{10,})")
_GDRIVE_RE = re.compile(r"^https?://drive\.google\.com/(?:file/d/([A-Za-z0-9_-]{10,})|(?:open|uc)\?(?:.*&)?id=([A-Za-z0-9_-]{10,}))")


_GFOLDER_RE = re.compile(r"^https?://drive\.google\.com/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]{10,})")
_ENTRY_RE = re.compile(r'<a href="([^"]+)"[^>]*>.*?<div class="flip-entry-title">([^<]+)</div>', re.S)


def _drive_folder(fid: str, url: str, domain: str, trust) -> dict:
    """A shared Drive folder as a list: each item with the link to open it
    (a subfolder lists in turn; a file downloads). Read through Drive's
    static folder view (2026-11-20: Andy's reference folder)."""
    import html as _html
    try:
        r = _guarded_get(f"https://drive.google.com/embeddedfolderview?id={fid}", trust, timeout=_FETCH_TIMEOUT,
                         headers={"User-Agent": "GAIA-Research/1.0 (educational AI assistant)"})
        r.raise_for_status()
    except Exception as e:
        return {"ok": False, "error": f"Couldn't open that Drive folder: {e}", "domain": domain}
    items = [(_html.unescape(n).strip(), link.split("?")[0]) for link, n in _ENTRY_RE.findall(r.text)]
    title = _html.unescape((re.search(r"<title>([^<]*)</title>", r.text) or [None, "Drive folder"])[1]).strip()
    if not items:
        return {"ok": False, "domain": domain,
                "error": "That Drive folder is empty, or not shared publicly ('Anyone with the link can view')."}
    lines = [f"- {'Folder' if '/folders/' in link else 'File'}: {name} -> {link}" for name, link in items]
    text = (f"Google Drive folder '{title}' ({len(items)} items). To open one, fetch its link "
            f"(web action=fetch, url=<link>); a long document can then be read in parts with find=<words>.\n"
            + "\n".join(lines))
    return {"ok": True, "title": title, "content": text, "domain": domain,
            "trust_tier": trust.tier_for_domain(domain), "format": "folder",
            "items": [{"name": n, "url": u, "kind": "folder" if "/folders/" in u else "file"} for n, u in items]}


def google_export_url(url: str) -> str:
    """The plain export of a shared Google file: a Doc as text, a Sheet as
    CSV, Slides as text, a Drive file as the file itself. Anything else as is."""
    m = _GDOC_RE.match(url or "")
    if m:
        kind, fid = m.groups()
        if kind == "document":
            return f"https://docs.google.com/document/d/{fid}/export?format=txt"
        if kind == "spreadsheets":
            return f"https://docs.google.com/spreadsheets/d/{fid}/export?format=csv"
        return f"https://docs.google.com/presentation/d/{fid}/export/txt"
    m = _GDRIVE_RE.match(url or "")
    if m:
        fid = m.group(1) or m.group(2)
        return f"https://drive.google.com/uc?export=download&id={fid}"
    return url


def web_fetch(params: dict) -> dict:
    """Fetch and extract text from a URL (allowlisted domains only).

    Params:
        url (str, required): The URL to fetch.
        keep_breaks (bool, optional): Return the whole page's text with its
            line and stanza breaks, for reading a poem or speech word for word.

    Returns dict with keys: ok, title, content, domain, trust_tier, bytes.
    """
    url = (params.get("url") or "").strip()
    if not url:
        raise ValueError("url is required")
    # A shared Google Doc / Drive link opens a viewer that renders in the
    # browser; its plain export is what she can read (2026-11-20, Andy's files)
    url = google_export_url(url)

    # Validate URL structure
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Credentials in the URL are not supported")
    domain = (parsed.hostname or "").lower().rstrip(".")
    if not domain:
        raise ValueError("Could not parse domain from URL")

    trust, _, fetch_lim = _get_config()

    # Domain gating: only fetch from allowlisted domains
    if trust.is_blocked(domain):
        return {
            "ok": False,
            "error": f"Domain '{domain}' is blocked. Cannot fetch content from this source.",
            "domain": domain,
            "trust_tier": "blocked",
        }
    if not trust.is_allowed(domain):
        return {
            "ok": False,
            "error": (
                f"Domain '{domain}' is not in the allowlist. "
                "Use web_search first to find content from trusted sources, "
                "then fetch from those results. If this site should be trusted, "
                f"you can ask to add it: web(action=trust_domain, domain={domain}, "
                "reason=...); Azrael approves it with his authenticator code."
            ),
            "domain": domain,
            "trust_tier": "unknown",
        }

    if not fetch_lim.allow():
        return {
            "ok": False,
            "error": "Rate limit exceeded for web_fetch. Try again later.",
            "remaining": fetch_lim.remaining,
        }

    folder = _GFOLDER_RE.match(url)
    if folder:
        return _drive_folder(folder.group(1), url, domain, trust)

    # Fetch the page
    try:
        resp = _guarded_get(
            url, trust,
            timeout=_FETCH_TIMEOUT,
            headers={"User-Agent": "GAIA-Research/1.0 (educational AI assistant)"},
        )
        resp.raise_for_status()
    except _FetchRefused as e:
        return {"ok": False, "error": f"Didn't fetch that URL: {e}", "domain": domain}
    except Exception as e:
        return {"ok": False, "error": f"Failed to fetch URL: {e}", "domain": domain}

    raw_bytes = resp.content
    content_type = resp.headers.get("Content-Type", "")

    # a restricted Google file sends a login page instead of the file
    if "accounts.google.com" in (getattr(resp, "url", "") or "") or (
            domain.endswith("google.com") and b"accounts.google.com/ServiceLogin" in raw_bytes[:20000]):
        return {"ok": False, "domain": domain,
                "error": "That Google file isn't shared publicly: set it to 'Anyone with the link can view'."}
    # plain text (a Google Doc's txt export): kept as it is, not run through
    # the HTML extractor
    if content_type.lower().startswith("text/plain"):
        text = raw_bytes[:_MAX_PDF_BYTES].decode("utf-8", errors="replace").lstrip("\ufeff").strip()
        title = next((ln.strip() for ln in text.splitlines() if ln.strip()), url)[:200]
        tier = trust.tier_for_domain(domain)
        _remember_lookup(params, f"{url} {title}".strip(), [{
            "title": title, "url": url, "snippet": text[:4000], "domain": domain, "trust_tier": tier}], "fetch")
        return {"ok": True, "title": title, "content": text, "domain": domain, "trust_tier": tier,
                "source_type": "trusted" if tier == "trusted" else "verified",
                "bytes": len(text), "word_count": len(text.split()), "format": "text"}

    # 2026-11-20: a PDF on a trusted site (the WSDOT Design Manual) is read
    # as text, the way gaia-web reads an attached PDF (pdftotext)
    if "pdf" in content_type.lower() or url.lower().split("?")[0].endswith(".pdf") or raw_bytes[:5] == b"%PDF-":
        if len(raw_bytes) > _MAX_PDF_BYTES:
            return {"ok": False, "domain": domain,
                    "error": f"That PDF is {len(raw_bytes) // 1048576} MB, over the {_MAX_PDF_BYTES // 1048576} MB I can read."}
        text = _pdf_text(raw_bytes)
        if not text:
            return {"ok": False, "error": "Couldn't read text from that PDF (scanned, or too large).",
                    "domain": domain}
        title = (params.get("title") or next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 8), url))[:200]
        tier = trust.tier_for_domain(domain)
        _remember_lookup(params, f"{url} {title}".strip(), [{
            "title": title, "url": url, "snippet": text[:4000],
            "domain": domain, "trust_tier": tier,
        }], "fetch")
        if len(text) > _LONG_DOC_CHARS or params.get("find"):
            text = _long_document(url, title, text, (params.get("find") or "").strip())
        return {"ok": True, "title": title, "content": text, "domain": domain, "trust_tier": tier,
                "source_type": "trusted" if tier == "trusted" else "verified",
                "bytes": len(text), "word_count": len(text.split()), "format": "pdf"}

    if len(raw_bytes) > _MAX_CONTENT_BYTES:
        raw_bytes = raw_bytes[:_MAX_CONTENT_BYTES]

    if "text" not in content_type and "html" not in content_type and "json" not in content_type:
        return {
            "ok": False,
            "error": f"Non-text content type: {content_type}",
            "domain": domain,
        }

    html = raw_bytes.decode("utf-8", errors="replace")

    if params.get("headlines"):
        # bxzc: a news site's front page, read for its stories. Its text is
        # menus and blurbs; its links to articles are the headlines.
        found = _headlines(html, url)
        return {"ok": True, "title": _extract_content(html, url)[0], "url": url,
                "domain": domain, "headlines": found, "count": len(found)}

    # Extract clean text via trafilatura → BeautifulSoup → regex fallback
    title, text = _extract_content(html, url)

    tier = trust.tier_for_domain(domain)
    _remember_lookup(params, f"{url} {title}".strip(), [{
        "title": title, "url": url, "snippet": text,
        "domain": domain, "trust_tier": tier,
    }], "fetch")
    # After remembering: lookups keep the article, not the page's menus.
    if params.get("keep_breaks"):
        text = _text_with_breaks(html) or text
    return {
        "ok": True,
        "title": title,
        "content": text,
        "domain": domain,
        "trust_tier": tier,
        "source_type": "trusted" if tier == "trusted" else "verified",
        "bytes": len(text),
        "word_count": len(text.split()),
    }


_BLOCK_TAGS = frozenset("""
address article aside blockquote center dd details div dl dt figcaption figure
form h1 h2 h3 h4 h5 h6 hr li main ol p pre section table tbody td th thead tr ul
""".split())


def _text_with_breaks(html: str) -> str:
    """A page's text with its breaks: one line per line, a blank line between
    stanzas. trafilatura flattens these, and sites mark a stanza in different
    ways: a <p> of <br> lines, a <p> or <div> holding only <br>, or a blank
    line inside pre-formatted text."""
    try:
        from bs4 import BeautifulSoup, NavigableString, Tag
    except ImportError:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "svg", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    lines = []
    current = []

    def end_line():
        text = " ".join("".join(current).replace("\xa0", " ").split())
        current.clear()
        if text:
            lines.append(text)

    def blank():
        end_line()
        if lines and lines[-1] != "":
            lines.append("")

    def walk(node):
        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString:
                    parts = re.split(r"\n[ \t\xa0]*\n", str(child))
                    for i, part in enumerate(parts):
                        if i:
                            blank()
                        pieces = part.split("\n") if _is_preformatted(node) else [part]
                        for j, piece in enumerate(pieces):
                            if j:
                                end_line()
                            current.append(piece)
            elif isinstance(child, Tag):
                if child.name == "br":
                    end_line()
                elif child.name in _BLOCK_TAGS:
                    end_line()
                    before = len(lines)
                    walk(child)
                    had_br = child.find("br") is not None
                    end_line()
                    if not child.get_text(strip=True).replace("\xa0", ""):
                        if had_br:
                            blank()
                    elif had_br and len(lines) - before > 1 and child.name in ("p", "blockquote", "div"):
                        blank()
                else:
                    walk(child)

    walk(soup.body or soup)
    end_line()
    return "\n".join(lines).strip()


def _is_preformatted(node) -> bool:
    style = (node.get("style") or "") if hasattr(node, "get") else ""
    return getattr(node, "name", "") == "pre" or "pre-" in style or "pre;" in style


def _headlines(html: str, url: str, limit: int = 10) -> list:
    """Links on a page that read like stories: a few words of text, pointing
    at an article on the same site (an id, a date or a long slug in the path),
    not a section, a login or a video."""
    from urllib.parse import urljoin, urlparse
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []
    site = ".".join((urlparse(url).hostname or "").split(".")[-2:])
    out, seen = [], set()
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        whole = " ".join(a.get_text(" ").split())
        # A card's link holds its heading and its summary: the heading is the headline.
        heading = a.find(["h1", "h2", "h3", "h4"])
        text = " ".join(heading.get_text(" ").split()) if heading else whole
        text = re.sub(r"^\d{1,2}\s+", "", text)  # "4 US midterm..." from a most-read list
        if not (25 <= len(text) <= 180) or len(text.split()) < 5:
            continue
        summary = whole[len(text):].strip() if heading and whole.startswith(text) else ""
        link = urljoin(url, a["href"]).split("#")[0]
        parts = urlparse(link)
        if not (parts.hostname or "").endswith(site) or link in seen or text in seen:
            continue
        path = parts.path.lower()
        if any(w in path for w in ("/video", "/live", "/login", "/subscribe", "/account", "/newsletter",
                                   "cookie", "privacy", "/usingthe")):
            continue
        last = [seg for seg in path.split("/") if seg][-1:] or [""]
        # An article: an id ("1954155", "c0lkz4e3rmxo"), a dated path, or a long slug.
        if not (re.search(r"\d{4,}|/20\d\d/", path) or last[0].count("-") >= 3
                or re.fullmatch(r"(?=[a-z0-9]*\d)[a-z0-9]{8,}", last[0])):
            continue
        seen.update((link, text))
        out.append({"title": text, "url": link, **({"snippet": summary[:300]} if summary else {})})
        if len(out) >= limit:
            break
    return out


def _extract_content(html: str, url: str) -> Tuple[str, str]:
    """Extract title and main text from HTML.

    Priority: trafilatura → BeautifulSoup → regex fallback.
    """
    title = ""
    text = ""

    # Try trafilatura (best for article extraction)
    try:
        import trafilatura
        result = trafilatura.extract(html, url=url, include_comments=False)
        if result and len(result) > 50:
            text = result
            # trafilatura doesn't always extract title; try BS4 for just the title
            title = _extract_title_bs4(html)
            return title, text
    except ImportError:
        pass
    except Exception as e:
        logger.debug("trafilatura extraction failed: %s", e)

    # Try BeautifulSoup
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        title = _extract_title_bs4(html)
        # Remove script/style elements
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        if text and len(text) > 50:
            return title, text
    except ImportError:
        pass
    except Exception as e:
        logger.debug("BeautifulSoup extraction failed: %s", e)

    # Regex fallback (last resort)
    title = _title_regex(html)
    # Strip all tags
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()

    return title, text


def _extract_title_bs4(html: str) -> str:
    """The page's title: <title>, else og:title, else the first <h1>.

    ecnc: httpbin's /html has no <title>; its name is the <h1> "Herman
    Melville - Moby-Dick", which trafilatura drops from the text. Without
    it Core was asked to name the work from the prose alone."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string and soup.title.string.strip():
            return soup.title.string.strip()
        og = soup.find("meta", attrs={"property": "og:title"})
        if og and (og.get("content") or "").strip():
            return og["content"].strip()
        h1 = soup.find("h1")
        return " ".join(h1.get_text(" ", strip=True).split()) if h1 else ""
    except Exception as e:
        logger.debug("BeautifulSoup title extraction failed (%s); using regex", e)
        return _title_regex(html)


def _title_regex(html: str) -> str:
    """Regex fallback for _extract_title_bs4: <title>, else the first <h1>."""
    for pattern in (r"<title[^>]*>(.*?)</title>", r"<h1[^>]*>(.*?)</h1>"):
        m = re.search(pattern, html, re.IGNORECASE | re.DOTALL)
        if m:
            text = re.sub(r"<[^>]+>", " ", m.group(1))
            text = " ".join(text.split())
            if text:
                return text
    return ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _domain_from_url(url: str) -> str:
    """Extract domain from a URL string."""
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""
