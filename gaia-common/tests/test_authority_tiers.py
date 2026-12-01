"""2nzm: one inventory of what she can do, with who may ask for it."""
from gaia_common.utils import domain_tools as dt


def test_every_action_has_a_valid_tier():
    for domain, spec in dt.DOMAIN_TOOLS.items():
        for action, a in (spec.get("actions") or {}).items():
            assert dt.authority_of(domain, action) in dt.AUTHORITY_TIERS, (domain, action)
            if "authority" in a:
                assert a["authority"] in dt.AUTHORITY_TIERS, (domain, action)


def test_approval_is_exactly_tier_three():
    for domain, spec in dt.DOMAIN_TOOLS.items():
        for action in (spec.get("actions") or {}):
            assert dt.is_sensitive(domain, action) == (dt.authority_of(domain, action) == "T3"), (domain, action)


def test_legacy_names_are_gated_like_their_domain_action():
    legacy = dt.sensitive_legacy_tools()
    assert {"write_file", "run_shell", "web_trust_domain", "adapter_activate", "adapter_delete"} <= legacy
    assert "read_file" not in legacy and "web_search" not in legacy


def test_behaviors_have_valid_tiers():
    for name, b in dt.BEHAVIOR_AUTHORITY.items():
        assert b["authority"] in dt.AUTHORITY_TIERS, name


def test_unknown_action_is_incapable():
    assert dt.authority_of("file", "levitate") == "T4"
