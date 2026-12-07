"""gjuh.13: asked for her status, she called introspect(status), which didn't
exist (10 of 10 failed, 2026-11-11..19, counted by the pattern miner)."""
from gaia_common.utils.domain_tools import is_sensitive, validate_domain_call


def test_status_is_her_state_now():
    assert validate_domain_call("introspect", "status") == validate_domain_call("introspect", "world")
    assert not is_sensitive("introspect", "status")
