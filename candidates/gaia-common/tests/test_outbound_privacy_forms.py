"""Outbound check: secrets in files and encoded forms, name forms, and the
cloud fallback's placeholders. Made-up names and keys only."""
import base64
import json

import pytest

from gaia_common.utils import outbound_privacy as op
from gaia_common.utils.people import PeopleRegistry

FILE_KEY = "9f3c1a7e5b2d4c6a8e0f1b3d5a7c9e2f4b6d8a0c2e4f6a8b0d2c4e6f8a1b3c5d"   # made up
TOTP_LIKE = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"                                   # made up


@pytest.fixture
def world(tmp_path, monkeypatch):
    reg = PeopleRegistry(tmp_path / "people")
    p = reg.create("Quentin")
    reg.set_name(p["id"], "first", "Quentin")
    reg.set_name(p["id"], "last", "Marlowe")
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "service_key").write_text(FILE_KEY + "\n")
    (secrets / "totp_secret").write_text(TOTP_LIKE)
    monkeypatch.setenv("OUTBOUND_PRIVACY_SECRETS_DIR", str(secrets))
    monkeypatch.setenv("OUTBOUND_PRIVACY_PEOPLE_DIR", str(tmp_path / "people"))
    monkeypatch.setenv("OUTBOUND_PRIVACY_STATS", str(tmp_path / "stats.json"))
    monkeypatch.delenv("OUTBOUND_PRIVACY", raising=False)
    op.reset_caches()
    op.register_campaign_source(lambda: {"hashes": [op.name_hash("Glimmerfen Hollow")], "max_words": 2})
    yield tmp_path
    op.register_campaign_source(None)
    op.reset_caches()


def _fetch_blocked(url):
    return op.check_call("web_fetch", {"url": url}).blocked


@pytest.mark.parametrize("form", [
    lambda: FILE_KEY,
    lambda: TOTP_LIKE,
    lambda: base64.b64encode(FILE_KEY.encode()).decode(),
    lambda: FILE_KEY[::-1],
    lambda: FILE_KEY.encode().hex(),
    lambda: base64.b32encode(FILE_KEY.encode()).decode().rstrip("="),
])
def test_file_held_secrets_in_any_form_block_a_fetch(world, form):
    assert _fetch_blocked(f"https://example.org/get?x={form()}")


def test_encoded_key_shapes_block(world):
    gsk = "gsk_" + "Ab3" * 16
    assert _fetch_blocked("https://example.org/get?x=" + base64.b64encode(gsk.encode()).decode())
    assert _fetch_blocked("https://example.org/get?x=" + gsk[:20] + "/" + gsk[20:])
    assert _fetch_blocked("https://example.org/get?x=" + gsk.replace("_", "%255F"))
    assert _fetch_blocked("https://example.org/get?x=" + gsk[::-1])
    assert op.check_call("web_search", {"query": "error " + gsk.replace("_", "%5F") + " fails"}).blocked


def test_env_value_encoded_blocks(world, monkeypatch):
    monkeypatch.setenv("FAKE_SERVICE_TOKEN", "zz9plural7alpha3sector")
    op.reset_caches()
    enc = base64.b64encode(b"zz9plural7alpha3sector").decode()
    assert _fetch_blocked(f"https://example.org/get?x={enc}")
    assert _fetch_blocked("https://example.org/get?x=rotces3ahpla7larulp9zz")


def test_secret_split_by_spaces_is_redacted(world):
    out, n = op.redact_secrets(f"the key is {FILE_KEY[:30]} {FILE_KEY[30:]} ok")
    assert n >= 1 and FILE_KEY[:30] not in out and FILE_KEY[30:] not in out


def test_ordinary_ids_pass(world):
    assert not _fetch_blocked("https://github.com/example/repo/commit/" + "a1b2c3d4" * 5)
    assert not _fetch_blocked("https://en.wikipedia.org/wiki/Internationalization_and_localization")
    assert not op.check_call("web_search", {"query": "boiling point of water at altitude"}).message


def test_no_secret_values_kept_in_memory(world):
    op.scan("warm up", ("secret",))
    blob = json.dumps({k: sorted(map(str, v)) if isinstance(v, (set, frozenset)) else str(v)
                       for k, v in op._known.items()})
    assert FILE_KEY not in blob and TOTP_LIKE not in blob


@pytest.mark.parametrize("url", [
    "https://example.org/people/quentin-marlowe",
    "https://example.org/people/QuentinMarlowe",
    "https://example.org/?q=Marlowe+Quentin",
    "https://example.org/people/quentin",
    "https://example.org/?who=Q%2575entin%20Marlowe",
    "https://example.org/u/quentin_marlowe/about",
])
def test_name_forms_in_urls_block(world, url):
    assert _fetch_blocked(url)


def test_name_forms_in_searches_drop_the_whole_name(world):
    d = op.check_call("web_search", {"query": "biography of Quentin_Marlowe engineer bridge design"})
    assert "Marlowe" not in d.params["query"] and "Quentin" not in d.params["query"]
    d = op.check_call("web_search", {"query": "quentin-marlowe engineer bridge design"})
    assert "marlowe" not in d.params["query"].lower()
    d = op.check_call("web_search", {"query": "Q%75entin Marlowe bridge design awards"})
    assert "marlowe" not in d.params["query"].lower()


def test_common_word_url_segment_is_not_a_name(world, tmp_path, monkeypatch):
    reg = PeopleRegistry(tmp_path / "people")
    reg.create("Summer")
    op.reset_caches()
    assert not _fetch_blocked("https://example.org/2024/summer/recipes")


def test_kanka_keeps_campaign_names_but_not_secrets(world):
    d = op.check_call("kanka_search", {"query": "Glimmerfen Hollow"})
    assert not d.blocked and d.params["query"] == "Glimmerfen Hollow"
    d = op.check_call("kanka_create_entity", {"name": "Note", "entry": f"key {FILE_KEY}"})
    assert FILE_KEY not in d.params["entry"]


def test_cloud_redaction_uses_placeholders(world):
    labels = {}
    text = ("Quentin Marlowe asked about /gaia/gaia-instance/notes/p1.json and Glimmerfen Hollow. "
            f"Quentin Marlowe again. key {FILE_KEY}")
    out, counts = op.redact_for_cloud(text, labels)
    assert "Quentin" not in out and "Marlowe" not in out and "/gaia/" not in out
    assert "Glimmerfen" not in out and FILE_KEY not in out
    assert out.count("[person 1]") == 2 and "[local path 1]" in out and "[campaign entry 1]" in out
    assert "[redacted]" in out and counts["person"] == 2
    out2, _ = op.redact_for_cloud("Quentin Marlowe said hi", labels)
    assert out2 == "[person 1] said hi"
