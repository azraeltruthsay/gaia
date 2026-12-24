"""The web tools open public addresses only, checked on every redirect hop."""
import json
from types import SimpleNamespace

import pytest

from gaia_mcp import browser_tools as bt
from gaia_mcp import egress_guard as eg
from gaia_mcp import web_tools as wt


@pytest.mark.parametrize("url", [
    "http://localhost/", "http://127.0.0.1/", "http://127.1/", "http://2130706433/",
    "http://0x7f.1/", "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://0.0.0.0/",
    "http://169.254.169.254/latest/meta-data", "http://10.0.0.5/", "http://192.168.1.1/",
    "http://172.28.0.9:8092/", "http://100.64.0.1/", "http://[fe80::1]/",
    "http://searchindex:9200/_search", "http://logviewer:8080/", "http://gaia-core:6415/",
    "http://box.internal/", "http://printer.local/", "http://example.org@searchindex:9200/",
    "file:///etc/passwd", "ftp://example.org/",
])
def test_internal_and_odd_urls_refused(url):
    with pytest.raises(ValueError):
        eg.check_url(url)


def test_name_resolving_to_private_address_refused(monkeypatch):
    monkeypatch.setattr(eg, "_resolve", lambda host: ["93.184.216.34", "172.28.0.4"])
    with pytest.raises(ValueError, match="internal network|private"):
        eg.check_url("https://friendly.example/")


def test_unresolvable_name_refused(monkeypatch):
    def boom(host):
        raise OSError("no such host")
    monkeypatch.setattr(eg, "_resolve", boom)
    with pytest.raises(ValueError, match="resolved"):
        eg.check_url("https://nowhere.example/")


def test_public_name_allowed():
    assert eg.check_url("https://en.wikipedia.org/wiki/Weld") == "en.wikipedia.org"


# ── browser ──────────────────────────────────────────────────────────────

class _Resp:
    def __init__(self, url, status=200, location=None, text="<html><title>T</title>hello</html>"):
        self.url, self.status_code, self.text = url, status, text
        self.headers = {"location": location} if location else {}
        self.is_redirect = location is not None

    def raise_for_status(self):
        pass


def test_browser_refuses_internal_host_directly():
    out = bt.browser_tool({"action": "browse", "url": "http://searchindex:9200/_cat/indices"})
    assert not out["ok"] and "Blocked host" in out["error"]


def test_browser_refuses_blocked_site():
    out = bt.browser_tool({"action": "browse", "url": "https://www.reddit.com/r/x"})
    assert not out["ok"] and "blocked list" in out["error"]


def test_browser_rechecks_each_redirect(monkeypatch):
    import httpx
    seen = []

    def fake_get(url, **kw):
        seen.append(url)
        assert kw.get("follow_redirects") is False
        return _Resp(url, 302, location="http://searchindex:9200/x")
    monkeypatch.setattr(httpx, "get", fake_get)
    out = bt.browser_tool({"action": "browse", "url": "https://hop.example/go"})
    assert not out["ok"] and "Blocked host" in out["error"]
    assert seen == ["https://hop.example/go"]


def test_browser_follows_public_redirect(monkeypatch):
    import httpx

    def fake_get(url, **kw):
        if url.endswith("/go"):
            return _Resp(url, 301, location="/final")
        return _Resp(url)
    monkeypatch.setattr(httpx, "get", fake_get)
    out = bt.browser_tool({"action": "browse", "url": "https://hop.example/go"})
    assert out["ok"] and out["url"] == "https://hop.example/final" and "hello" in out["content"]


# ── web_fetch ────────────────────────────────────────────────────────────

@pytest.fixture
def fetch_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))
    wt._trust_config = None
    monkeypatch.setattr(wt, "_remember_lookup", lambda *a, **k: None)
    yield
    wt._trust_config = None


def _page(url, location=None):
    return SimpleNamespace(url=url, content=b"<html><title>Page</title><p>Some text here.</p></html>",
                           headers={"Content-Type": "text/html", **({"Location": location} if location else {})},
                           is_redirect=location is not None, raise_for_status=lambda: None)


def test_fetch_redirect_to_internal_host_refused(monkeypatch, fetch_env):
    seen = []

    def fake_get(url, **kw):
        seen.append(url)
        assert kw.get("allow_redirects") is False
        return _page(url, location="http://searchindex:9200/_cat/indices")
    monkeypatch.setattr("requests.get", fake_get)
    out = wt.web_fetch({"url": "https://github.com/redirect"})
    assert not out["ok"] and "Blocked host" in out["error"]
    assert seen == ["https://github.com/redirect"]


def test_fetch_redirect_to_unlisted_site_refused(monkeypatch, fetch_env):
    monkeypatch.setattr("requests.get", lambda url, **kw: _page(url, location="https://elsewhere.example/x"))
    out = wt.web_fetch({"url": "https://github.com/redirect"})
    assert not out["ok"] and "not in the allowlist" in out["error"]


def test_fetch_redirect_to_export_host_followed(monkeypatch, fetch_env):
    def fake_get(url, **kw):
        if "github.com" in url and "githubusercontent" not in url:
            return _page(url, location="https://raw.githubusercontent.com/o/r/main/README")
        return _page(url)
    monkeypatch.setattr("requests.get", fake_get)
    out = wt.web_fetch({"url": "https://github.com/o/r/raw/main/README"})
    assert out["ok"] and "Some text" in out["content"]


def test_fetch_refuses_internal_first_hop(fetch_env):
    with pytest.raises(ValueError):
        wt.web_fetch({"url": "https://github.com@searchindex:9200/"})


def test_test_endpoint_not_on_default_allowlist():
    trust = wt.SourceTrustConfig({})
    assert not trust.is_allowed("httpbin.org")
    assert not trust.is_allowed("raw.githubusercontent.com")   # redirect target only
    assert trust.is_redirect_target("raw.githubusercontent.com")


# ── trusted sites list ───────────────────────────────────────────────────

def test_unsigned_trusted_site_ignored_in_enforce(monkeypatch, fetch_env, tmp_path):
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "trusted_added.json").write_text(json.dumps({"domains": [{"domain": "planted.example"}]}))
    monkeypatch.setenv("TRUSTED_SITES_MODE", "enforce")
    assert wt.approved_domains() == []
    monkeypatch.setenv("TRUSTED_SITES_MODE", "log")
    assert wt.approved_domains() == ["planted.example"]


def test_approved_site_signed_and_kept_in_enforce(monkeypatch, fetch_env, tmp_path):
    monkeypatch.setenv("TRUSTED_SITES_MODE", "enforce")
    out = wt.web_trust_domain({"domain": "manuals.example.org", "reason": "design manual"})
    assert out["ok"]
    entry = json.loads((tmp_path / "web" / "trusted_added.json").read_text())["domains"][0]
    assert entry.get("sig")
    assert wt.approved_domains() == ["manuals.example.org"]
    # an edited entry no longer verifies
    entry["domain"] = "other.example.org"
    (tmp_path / "web" / "trusted_added.json").write_text(json.dumps({"domains": [entry]}))
    assert wt.approved_domains() == []
