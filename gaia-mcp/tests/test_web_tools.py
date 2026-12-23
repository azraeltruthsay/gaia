"""Tests for GAIA MCP web_search and web_fetch tools."""

import sys
import time
import types
from unittest.mock import patch, MagicMock

import pytest

from gaia_mcp import web_tools
from gaia_mcp.web_tools import (
    SourceTrustConfig,
    _RateLimiter,
    web_search,
    web_fetch,
    _domain_from_url,
)


# ---------------------------------------------------------------------------
# SourceTrustConfig
# ---------------------------------------------------------------------------

class TestSourceTrustConfig:

    def test_default_tiers(self):
        cfg = SourceTrustConfig()
        assert cfg.tier_for_domain("wikipedia.org") == "trusted"
        assert cfg.tier_for_domain("github.com") == "reliable"
        assert cfg.tier_for_domain("reddit.com") == "blocked"
        assert cfg.tier_for_domain("example.com") == "unknown"

    def test_subdomain_matching(self):
        cfg = SourceTrustConfig()
        assert cfg.tier_for_domain("en.wikipedia.org") == "trusted"
        assert cfg.tier_for_domain("m.wikipedia.org") == "trusted"
        assert cfg.tier_for_domain("old.reddit.com") == "blocked"
        assert cfg.tier_for_domain("docs.github.com") == "reliable"

    def test_is_allowed(self):
        cfg = SourceTrustConfig()
        assert cfg.is_allowed("wikipedia.org") is True
        assert cfg.is_allowed("github.com") is True
        assert cfg.is_allowed("reddit.com") is False
        assert cfg.is_allowed("example.com") is False

    def test_is_blocked(self):
        cfg = SourceTrustConfig()
        assert cfg.is_blocked("reddit.com") is True
        assert cfg.is_blocked("x.com") is True
        assert cfg.is_blocked("wikipedia.org") is False

    def test_custom_config_overrides(self):
        custom = {
            "trusted_domains": ["mysite.org"],
            "reliable_domains": ["helper.com"],
            "blocked_domains": ["evil.net"],
        }
        cfg = SourceTrustConfig(custom)
        assert cfg.tier_for_domain("mysite.org") == "trusted"
        assert cfg.tier_for_domain("helper.com") == "reliable"
        assert cfg.tier_for_domain("evil.net") == "blocked"
        # Defaults no longer present
        assert cfg.tier_for_domain("wikipedia.org") == "unknown"

    def test_domains_for_content_type(self):
        cfg = SourceTrustConfig()
        poem_domains = cfg.domains_for_content_type("poem")
        assert "gutenberg.org" in poem_domains
        assert "poetryfoundation.org" in poem_domains
        assert cfg.domains_for_content_type("nonexistent") == []


# ---------------------------------------------------------------------------
# _RateLimiter
# ---------------------------------------------------------------------------

class TestRateLimiter:

    def test_allows_within_limit(self):
        limiter = _RateLimiter(max_calls=3, window_seconds=60)
        assert limiter.allow() is True
        assert limiter.allow() is True
        assert limiter.allow() is True
        assert limiter.allow() is False

    def test_remaining_count(self):
        limiter = _RateLimiter(max_calls=5, window_seconds=60)
        assert limiter.remaining == 5
        limiter.allow()
        assert limiter.remaining == 4

    def test_window_expiry(self):
        limiter = _RateLimiter(max_calls=1, window_seconds=1)
        assert limiter.allow() is True
        assert limiter.allow() is False
        time.sleep(1.1)
        assert limiter.allow() is True


# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------

class TestWebSearch:

    def setup_method(self):
        """Reset module singletons before each test."""
        import gaia_mcp.web_tools as wt
        wt._trust_config = None
        wt._search_limiter = None
        wt._fetch_limiter = None

    def test_missing_query_raises(self):
        with pytest.raises(ValueError, match="query is required"):
            web_search({})

    @patch("gaia_mcp.web_tools._ddg_search")
    @patch("gaia_mcp.web_tools._get_config")
    def test_basic_search_returns_results(self, mock_config, mock_ddg):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        mock_ddg.return_value = [
            {"title": "Ozymandias", "href": "https://www.poetryfoundation.org/poems/46565/ozymandias", "body": "By Shelley"},
            {"title": "Wiki", "href": "https://en.wikipedia.org/wiki/Ozymandias", "body": "A poem"},
        ]

        result = web_search({"query": "Ozymandias Shelley"})
        assert result["ok"] is True
        assert len(result["results"]) == 2
        assert result["results"][0]["trust_tier"] == "trusted"
        assert result["results"][0]["domain"] == "www.poetryfoundation.org"

    @patch("gaia_mcp.web_tools._ddg_search")
    @patch("gaia_mcp.web_tools._get_config")
    def test_blocked_domains_filtered(self, mock_config, mock_ddg):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        mock_ddg.return_value = [
            {"title": "Good", "href": "https://wikipedia.org/wiki/test", "body": "Good"},
            {"title": "Bad", "href": "https://reddit.com/r/test", "body": "Bad"},
        ]

        result = web_search({"query": "test"})
        assert result["ok"] is True
        assert len(result["results"]) == 1
        assert result["filtered_count"] == 1

    @patch("gaia_mcp.web_tools._ddg_search")
    @patch("gaia_mcp.web_tools._get_config")
    def test_rate_limit_blocks(self, mock_config, mock_ddg):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=0, window_seconds=3600)  # already exhausted
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        result = web_search({"query": "test"})
        assert result["ok"] is False
        assert "Rate limit" in result["error"]

    @patch("gaia_mcp.web_tools._ddg_search")
    @patch("gaia_mcp.web_tools._get_config")
    def test_content_type_adds_site_clause(self, mock_config, mock_ddg):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)
        mock_ddg.return_value = []

        web_search({"query": "Ozymandias", "content_type": "poem"})
        # Verify the effective query includes site: clauses
        call_args = mock_ddg.call_args[0][0]
        assert "site:gutenberg.org" in call_args
        assert "site:poetryfoundation.org" in call_args


# ---------------------------------------------------------------------------
# web_fetch
# ---------------------------------------------------------------------------

class TestWebFetch:

    def setup_method(self):
        import gaia_mcp.web_tools as wt
        wt._trust_config = None
        wt._search_limiter = None
        wt._fetch_limiter = None

    def test_missing_url_raises(self):
        with pytest.raises(ValueError, match="url is required"):
            web_fetch({})

    def test_invalid_scheme_raises(self):
        with pytest.raises(ValueError, match="Unsupported URL scheme"):
            web_fetch({"url": "ftp://example.com/file"})

    @patch("gaia_mcp.web_tools._get_config")
    def test_blocked_domain_rejected(self, mock_config):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        result = web_fetch({"url": "https://reddit.com/r/poetry"})
        assert result["ok"] is False
        assert result["trust_tier"] == "blocked"

    @patch("gaia_mcp.web_tools._get_config")
    def test_unknown_domain_rejected(self, mock_config):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        result = web_fetch({"url": "https://randomsite.xyz/page"})
        assert result["ok"] is False
        assert result["trust_tier"] == "unknown"
        assert "allowlist" in result["error"]

    @patch("requests.get")
    @patch("gaia_mcp.web_tools._extract_content")
    @patch("gaia_mcp.web_tools._get_config")
    def test_successful_fetch(self, mock_config, mock_extract, mock_get):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        mock_resp = MagicMock()
        mock_resp.content = b"<html><title>Test</title><body>Hello world</body></html>"
        mock_resp.headers = {"Content-Type": "text/html"}
        mock_get.return_value = mock_resp

        mock_extract.return_value = ("Test", "Hello world")

        result = web_fetch({"url": "https://en.wikipedia.org/wiki/Test"})
        assert result["ok"] is True
        assert result["title"] == "Test"
        assert result["content"] == "Hello world"
        assert result["trust_tier"] == "trusted"

    @patch("gaia_mcp.web_tools._get_config")
    def test_rate_limit_blocks_fetch(self, mock_config):
        trust = SourceTrustConfig()
        search_lim = _RateLimiter(max_calls=100, window_seconds=3600)
        fetch_lim = _RateLimiter(max_calls=0, window_seconds=3600)
        mock_config.return_value = (trust, search_lim, fetch_lim)

        result = web_fetch({"url": "https://wikipedia.org/wiki/Test"})
        assert result["ok"] is False
        assert "Rate limit" in result["error"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TestHelpers:

    def test_domain_from_url(self):
        assert _domain_from_url("https://en.wikipedia.org/wiki/Test") == "en.wikipedia.org"
        assert _domain_from_url("https://example.com:8080/path") == "example.com:8080"
        assert _domain_from_url("invalid") == ""


class TestAbsoluteResults:
    """yx93: ddgs's Google results can be relative redirects nothing can fetch."""

    # The text engines ddgs 9.16 has (1pzf).
    TEXT_ENGINES = ("brave", "duckduckgo", "grokipedia", "mojeek", "startpage", "wikipedia", "yahoo")

    def _ddgs(self, monkeypatch, *batches, engines=TEXT_ENGINES):
        calls = iter(batches)
        seen = self.backends = []

        class FakeDDGS:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def text(self, query, max_results=5, backend="auto"):
                seen.append(backend)
                return next(calls)

        fake = types.ModuleType("ddgs")
        fake.DDGS = FakeDDGS
        monkeypatch.setitem(sys.modules, "ddgs", fake)
        fake_engines = types.ModuleType("ddgs.engines")
        fake_engines.ENGINES = {"text": {name: object for name in engines}}
        monkeypatch.setitem(sys.modules, "ddgs.engines", fake_engines)

    def test_relative_links_are_dropped(self):
        rows = [{"href": "/url?opi=89978449&q=CAES"}, {"href": "https://www.gutenberg.org/x"}, {"url": "http://a.org"}, {}]
        assert web_tools._absolute_results(rows) == rows[1:3]

    def test_asks_again_when_every_link_is_relative(self, monkeypatch):
        good = {"href": "https://www.gutenberg.org/x"}
        self._ddgs(monkeypatch, [{"href": "/url?q=a"}], [good])
        assert web_tools._ddg_search("q", 5) == [good]

    def test_random_engines_empty_then_the_working_ones(self, monkeypatch):
        """wdzh: "auto" landed on engines that answer nothing; ask the ones that work."""
        good = {"href": "https://en.wikipedia.org/wiki/Tungsten"}
        monkeypatch.delenv("WEB_SEARCH_FALLBACK_BACKENDS", raising=False)
        self._ddgs(monkeypatch, [], [], [good])
        assert web_tools._ddg_search("q", 5) == [good]
        assert self.backends == ["auto", "auto", "duckduckgo"]

    def test_fallback_asks_one_engine_at_a_time_until_one_answers(self, monkeypatch, caplog):
        """1pzf: the log names the engine that served the search."""
        good = {"href": "https://example.org/tungsten"}
        monkeypatch.setenv("WEB_SEARCH_FALLBACK_BACKENDS", "mojeek,brave,yahoo")
        self._ddgs(monkeypatch, [], [], [], [good])
        with caplog.at_level("INFO", logger="GAIA.WebTools"):
            assert web_tools._ddg_search("q", 5) == [good]
        assert self.backends == ["auto", "auto", "mojeek", "brave"]
        assert "found 1 on brave" in caplog.text

    def test_names_ddgs_lacks_are_dropped_not_passed_on(self, monkeypatch, caplog):
        """1pzf: ddgs swaps a name it lacks for random engines; never hand it one."""
        good = {"href": "https://example.org/x"}
        monkeypatch.setenv("WEB_SEARCH_FALLBACK_BACKENDS", "bing,google,brave")
        web_tools._warned_backend_specs.discard("bing,google,brave")
        self._ddgs(monkeypatch, [], [], [good])
        with caplog.at_level("WARNING", logger="GAIA.WebTools"):
            assert web_tools._ddg_search("q", 5) == [good]
        assert self.backends == ["auto", "auto", "brave"]
        assert "bing, google are not in the installed ddgs" in caplog.text

    def test_only_unknown_names_means_no_fallback_search(self, monkeypatch):
        monkeypatch.setenv("WEB_SEARCH_FALLBACK_BACKENDS", "bing,google")
        self._ddgs(monkeypatch, [], [])
        monkeypatch.setitem(sys.modules, "duckduckgo_search", None)
        import requests
        monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
        assert web_tools._ddg_search("q", 5) == []
        assert self.backends == ["auto", "auto"]

    def test_unknown_backend_is_an_error_when_strict(self):
        with pytest.raises(ValueError, match="bing"):
            web_tools.resolve_backends("duckduckgo,bing", frozenset(self.TEXT_ENGINES), strict=True)

    def test_default_fallback_is_valid_for_a_ddgs_like_the_installed_one(self):
        assert web_tools.resolve_backends(
            web_tools.DEFAULT_FALLBACK_BACKENDS, frozenset(self.TEXT_ENGINES), strict=True
        ) == web_tools.DEFAULT_FALLBACK_BACKENDS.split(",")

    def test_default_fallback_is_valid_for_the_installed_ddgs(self, monkeypatch):
        """Fails loudly when a ddgs upgrade drops an engine the default names.
        Reads the package's engine table only; no search is made."""
        monkeypatch.delitem(sys.modules, "ddgs", raising=False)
        monkeypatch.delitem(sys.modules, "ddgs.engines", raising=False)
        pytest.importorskip("ddgs")
        available = web_tools._ddgs_text_backends()
        assert available, "installed ddgs reports no text engines"
        web_tools.resolve_backends(web_tools.DEFAULT_FALLBACK_BACKENDS, available, strict=True)

    def test_serving_engine_is_recorded_on_auto(self, monkeypatch, caplog):
        """1pzf: on "auto" the log names the engine that answered, not "auto"."""
        good = {"href": "https://example.org/y"}

        class Engine:
            def __init__(self, name, rows):
                self.name, self._rows = name, rows

            def search(self, query, **kw):
                return self._rows

        class FakeDDGS:
            def __init__(self):
                self._engines = [Engine("wikipedia", None), Engine("yahoo", [good])]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def _get_engines(self, category, backend):
                return self._engines

            def text(self, query, max_results=5, backend="auto"):
                rows = []
                for engine in self._get_engines("text", backend):
                    rows += engine.search(query) or []
                return rows

        fake = types.ModuleType("ddgs")
        fake.DDGS = FakeDDGS
        monkeypatch.setitem(sys.modules, "ddgs", fake)
        with caplog.at_level("INFO", logger="GAIA.WebTools"):
            assert web_tools._ddgs_text("q", 5) == [good]
        assert "1 results from yahoo (asked auto)" in caplog.text

    def test_fallback_engines_can_be_switched_off(self, monkeypatch):
        monkeypatch.setenv("WEB_SEARCH_FALLBACK_BACKENDS", "")
        self._ddgs(monkeypatch, [], [])
        monkeypatch.setitem(sys.modules, "duckduckgo_search", None)
        import requests
        monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
        assert web_tools._ddg_search("q", 5) == []
        assert self.backends == ["auto", "auto"]


class TestTextWithBreaks:
    """yx93: sites mark a stanza in different ways; all must come out the same."""

    WANT = "One\nTwo\n\nThree\nFour"

    def _check(self, html):
        from gaia_mcp.web_tools import _text_with_breaks
        assert _text_with_breaks(f"<html><body>{html}</body></html>") == self.WANT

    def test_paragraph_of_br_lines(self):
        self._check("<p>One<br>\nTwo</p><p>Three<br>Four</p>")

    def test_line_divs_with_br_only_div_between(self):
        self._check("<div>One<br></div><div>Two<br></div><div><br></div><div>Three<br></div><div>Four<br></div>")

    def test_line_paragraphs_with_empty_paragraph_between(self):
        self._check("<p>One</p><p>Two</p><p><br></p><p>Three</p><p>Four</p>")

    def test_preformatted_text(self):
        self._check('<pre>One\nTwo\n\nThree\nFour</pre>')

    def test_inline_tags_stay_on_their_line_and_scripts_go(self):
        from gaia_mcp.web_tools import _text_with_breaks
        assert _text_with_breaks("<body><script>x()</script><p><em>One</em> two</p></body>") == "One two"
