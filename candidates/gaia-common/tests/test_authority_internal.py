"""Tool names called directly (not offered to her) have tiers like actions;
who asked is a plain mapping; codes are kept out of logs; a code is used once."""
import pyotp

from gaia_common.utils import domain_tools as dt
from gaia_common.utils.approval_code import redact_approval_code
from gaia_common.utils.totp import TotpVerifier


def test_every_internal_name_has_a_valid_tier():
    for name in dt.INTERNAL_ACTIONS:
        assert dt.authority_of(dt.INTERNAL_DOMAIN, name) in ("T1", "T2", "T3"), name
        assert dt.tier_map()[f"internal.{name}"] == dt.authority_of(dt.INTERNAL_DOMAIN, name)


def test_internal_names_are_not_offered_as_tools():
    assert "internal" not in dt.DOMAIN_TOOLS
    assert "kg_world_delete" not in dt.known_tool_names()
    assert dt.call_problem("internal", "kg_world_delete") == "unknown_tool"


def test_destructive_internal_names_are_writes_and_gated():
    writes = dt.writing_legacy_tools()
    for n in ("kg_world_delete", "kg_world_gc", "kg_merge_apply", "kg_merge_approve", "kg_merge_reverse",
              "palace_restore", "palace_lifecycle_sweep", "workspace_delete_sheet", "replace"):
        assert n in writes, n
        assert dt.authority_of(*dt.legacy_action(n)) in ("T2", "T3"), n
    for n in ("kg_world_list", "palace_recall", "workspace_read", "gpu_status"):
        assert n not in writes and dt.authority_of(*dt.legacy_action(n)) == "T1"


def test_replace_follows_file_write():
    assert dt.authority_of("internal", "replace") == dt.authority_of("file", "write") == "T3"
    assert "replace" in dt.sensitive_legacy_tools()


def test_an_untrusted_pin_makes_internal_names_need_approval():
    dt.set_pin({})
    try:
        assert dt.authority_of("internal", "kg_world_list") == "T3"
    finally:
        dt.set_pin(None)


def test_a_removed_action_is_held_at_its_pinned_tier():
    tiers = dict(dt.tier_map(), **{"web.vanished": "T3"})
    dt.set_pin(tiers, {"web.vanished": "web_vanished"})
    try:
        assert dt.legacy_action("web_vanished") == ("web", "vanished")
        assert dt.authority_of("web", "vanished") == "T3"
        assert "web_vanished" in dt.sensitive_legacy_tools()
    finally:
        dt.set_pin(None)
    assert dt.legacy_action("web_vanished") is None


def test_removed_sorts_with_loosenings():
    ch = dt.tier_changes({"a.x": "T1", "b.y": "T3"}, {"a.x": "T2"})
    assert ch[0]["change"] == "removed"


def test_speaker_kinds():
    assert dt.speaker_kind(None) == "missing"
    assert dt.speaker_kind("someone") == "malformed"
    assert dt.speaker_kind({"operator": True}) == "operator"
    assert dt.speaker_kind(dict(dt.BACKGROUND_SPEAKER)) == "background"
    assert dt.speaker_kind({"operator": "yes"}) == "person"


def test_codes_are_redacted():
    assert redact_approval_code("482913") == "[approval code]"
    assert redact_approval_code(" 482913. ") == "[approval code]"
    assert redact_approval_code("call me at 482913 later") == "call me at 482913 later"
    assert redact_approval_code(None) is None


def test_every_code_used_in_the_window_is_refused_again():
    secret = pyotp.random_base32()
    v = TotpVerifier(secret)
    totp = pyotp.TOTP(secret)
    import time
    now = time.time()
    a, b = totp.at(now), totp.at(now - 30)
    if a == b:
        return
    assert v.verify(a) and v.verify(b)
    assert not v.verify(a) and not v.verify(b)
