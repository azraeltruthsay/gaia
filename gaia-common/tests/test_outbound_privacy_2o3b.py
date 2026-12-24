"""2o3b: one check for everything she sends outside. Made-up names only."""
import json

import pytest

from gaia_common.utils import outbound_privacy as op
from gaia_common.utils.people import PeopleRegistry


@pytest.fixture
def world(tmp_path, monkeypatch):
    reg = PeopleRegistry(tmp_path / "people")
    p = reg.create("Quillon")
    reg.set_name(p["id"], "first", "Quillon")
    reg.set_name(p["id"], "last", "Marrowby")
    reg.create("Tessaly Vunbright")
    monkeypatch.setenv("OUTBOUND_PRIVACY_PEOPLE_DIR", str(tmp_path / "people"))
    monkeypatch.setenv("OUTBOUND_PRIVACY_STATS", str(tmp_path / "stats.json"))
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    op.reset_caches()
    op.register_campaign_source(lambda: {"hashes": [op.name_hash("Glimmerfen Hollow")], "max_words": 2})
    yield tmp_path
    op.register_campaign_source(None)
    op.reset_caches()


def stats(world):
    return json.loads((world / "stats.json").read_text())


def test_a_plain_search_goes_out_unchanged(world):
    d = op.check_call("web_search", {"query": "boiling point of water at altitude", "max_results": 3})
    assert not d.blocked and not d.message
    assert d.params == {"query": "boiling point of water at altitude", "max_results": 3}


def test_a_registry_name_is_left_out_when_the_rest_still_searches(world):
    d = op.check_call("web_search", {"query": "Quillon Marrowby favourite sourdough starter recipe"})
    assert not d.blocked
    assert "Quillon" not in d.params["query"] and "Marrowby" not in d.params["query"]
    assert "sourdough starter recipe" in d.params["query"]
    assert d.kinds == ["person"] and "someone I know" in d.message
    assert stats(world)["redacted"] == 1


def test_a_search_that_is_only_a_name_does_not_go(world):
    d = op.check_call("web_search", {"query": "who is tessaly vunbright"})
    assert d.blocked and d.kinds == ["person"]
    assert "didn't search" in d.message
    r = d.refusal("web_search")
    assert r["ok"] is False and r["privacy_blocked"] is True
    assert "Tessaly" not in json.dumps(r) and "tessaly" not in json.dumps(r)
    assert stats(world)["blocked"] == 1 and stats(world)["by_kind"]["person"] == 1


def test_a_first_name_inside_a_longer_name_is_someone_else(world):
    d = op.check_call("web_search", {"query": "Quillon Drake albums discography"})
    assert not d.message and d.params["query"] == "Quillon Drake albums discography"


def test_a_lowercase_single_word_is_not_a_name(world):
    assert op.scan("quillon shaped crossguard history", ("person",)) == []
    assert [h.kind for h in op.scan("Ask Quillon about the crossguard", ("person",))] == ["person"]


def test_campaign_entries_are_left_out(world):
    d = op.check_call("web_search", {"query": "Glimmerfen Hollow"})
    assert d.blocked and d.kinds == ["campaign"]


def test_a_secret_always_blocks_a_search(world, monkeypatch):
    fake = "gsk_" + "Ab3" * 10
    d = op.check_call("web_search", {"query": f"why does {fake} fail with 401 errors"})
    assert d.blocked and d.kinds == ["secret"]
    assert fake not in json.dumps(d.refusal("web_search"))


def test_this_process_s_own_key_values_are_secrets(world, monkeypatch):
    monkeypatch.setenv("SOMETHING_API_KEY", "zz9plural7alpha3sector")
    assert [h.kind for h in op.scan("key is zz9plural7alpha3sector ok")] == ["secret"]
    monkeypatch.setenv("CACHE_KEY_PREFIX", "conversation_cache")   # a setting, not a key
    assert op.scan("the conversation_cache table", ("secret",)) == []


def test_local_paths_are_left_out_of_searches(world):
    d = op.check_call("web_search", {"query": "parse error in /gaia/gaia-instance/knowledge/notes.md yaml frontmatter"})
    assert "/gaia" not in d.params["query"] and d.kinds == ["path"]
    assert "yaml frontmatter" in d.params["query"]


def test_a_url_carrying_private_text_is_not_fetched(world):
    assert op.check_call("web_fetch", {"url": "https://example.org/search?q=quillon+marrowby"}).blocked
    assert op.check_call("browser_browse", {"url": "https://example.org/?f=%2Fgaia%2Fgaia-instance%2Fx"}).blocked
    ok = op.check_call("web_fetch", {"url": "https://github.com/example/gaia/blob/main/README.md"})
    assert not ok.blocked and not ok.message


def test_content_keeps_names_but_loses_secrets_and_host_paths(world):
    fake = "ghp_" + "Zx9" * 12
    d = op.check_call("discord_post", {"message": f"Quillon, the token {fake} lives in /gaia/gaia-instance/secrets"})
    assert not d.blocked
    msg = d.params["message"]
    assert msg.startswith("Quillon") and fake not in msg and "/gaia/" not in msg and "[redacted]" in msg


def test_other_methods_are_untouched(world):
    d = op.check_call("palace_store", {"content": "Quillon Marrowby /gaia/gaia-instance"})
    assert not d.blocked and not d.message


def test_off_switch(world, monkeypatch):
    monkeypatch.setenv("OUTBOUND_PRIVACY", "0")
    assert not op.check_call("web_search", {"query": "who is tessaly vunbright"}).blocked


def test_a_broken_check_fails_closed_for_searches(world, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("nope")
    monkeypatch.setattr(op, "scan", boom)
    assert op.check_call("web_search", {"query": "anything at all here"}).blocked
    assert not op.check_call("discord_post", {"message": "hello there"}).blocked


def test_redact_secrets_only_touches_secrets(world):
    fake = "sk-" + "q1W" * 9
    out, n = op.redact_secrets(f"Quillon said {fake} in /gaia/gaia-instance")
    assert n == 1 and fake not in out and "Quillon" in out and "/gaia/gaia-instance" in out
