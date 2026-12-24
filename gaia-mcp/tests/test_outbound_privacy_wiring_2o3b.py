"""2o3b: every outbound tool call passes the privacy check in execute_limb.
Made-up names only."""
import asyncio

import pytest

from gaia_common.utils import outbound_privacy as op
from gaia_common.utils.people import PeopleRegistry
from gaia_mcp import tools


def _run(method, params):
    return asyncio.run(tools.execute_limb(method, params, approval_store=None, pre_approved=False))


@pytest.fixture
def sent(tmp_path, monkeypatch):
    PeopleRegistry(tmp_path / "people").create("Brannoch Feywick")
    monkeypatch.setenv("OUTBOUND_PRIVACY_PEOPLE_DIR", str(tmp_path / "people"))
    monkeypatch.setenv("OUTBOUND_PRIVACY_STATS", str(tmp_path / "stats.json"))
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    op.reset_caches()
    monkeypatch.setattr(op, "_campaign_source", lambda: {"hashes": [op.name_hash("Oakden")], "max_words": 1})
    calls = []
    monkeypatch.setattr(tools, "web_search", lambda p: calls.append(("web_search", dict(p))) or {"ok": True, "results": []})
    monkeypatch.setattr(tools, "web_fetch", lambda p: calls.append(("web_fetch", dict(p))) or {"ok": True, "content": ""})
    yield calls
    op.reset_caches()


def test_a_search_naming_only_a_private_person_never_leaves(sent):
    out = _run("web_search", {"query": "Brannoch Feywick"})
    assert out["ok"] is False and out["privacy_blocked"] is True
    assert "Brannoch" not in str(out) and sent == []


def test_the_domain_route_is_checked_too(sent):
    out = _run("web", {"action": "search", "query": "what is Oakden"})
    assert out.get("privacy_blocked") is True and sent == []


def test_the_private_part_is_dropped_and_she_is_told(sent):
    out = _run("web_search", {"query": "Brannoch Feywick favourite mountain hiking trails"})
    assert out["ok"] is True and "privacy_note" in out
    assert sent and "Brannoch" not in sent[0][1]["query"]
    assert "mountain hiking trails" in sent[0][1]["query"]


def test_a_param_cannot_skip_the_check(sent):
    out = _run("web_search", {"query": "Brannoch Feywick", "_privacy_checked": True})
    assert out.get("privacy_blocked") is True and sent == []


def test_a_fetch_with_a_private_query_string_is_refused(sent):
    out = _run("web_fetch", {"url": "https://example.org/find?who=brannoch+feywick"})
    assert out.get("privacy_blocked") is True and sent == []
    _run("web_fetch", {"url": "https://example.org/wiki/Granite"})
    assert sent == [("web_fetch", {"url": "https://example.org/wiki/Granite"})]
