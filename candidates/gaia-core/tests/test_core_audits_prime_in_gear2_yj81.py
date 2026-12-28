"""yj81.1: in gear 2 nothing reviewed Prime's replies (the audit skipped
FOCUSING). Core on the CPU audits them now; gear 1 is unchanged."""
import io
import json

import pytest

import gaia_core.cognition.cross_tier_audit as cta


def _state(monkeypatch, state, core=("cpu", True), prime=("cpu", True)):
    body = {"state": state, "tiers": {
        "core": {"device": core[0], "model_loaded": core[1]},
        "prime": {"device": prime[0], "model_loaded": prime[1]}}}
    monkeypatch.setattr(cta.urllib.request, "urlopen",
                        lambda req, timeout=None: io.BytesIO(json.dumps(body).encode()))


def test_gear_two_lets_core_on_the_cpu_audit(monkeypatch):
    _state(monkeypatch, "focusing", core=("cpu", True), prime=("cuda", True))
    assert cta._lifecycle_allows_audit() == (True, cta.CORE_AUDITS)
    assert cta.audit_roles(cta.CORE_AUDITS) == ("core", "prime")


@pytest.mark.parametrize("core", [("cpu", False), ("unloaded", False), ("cuda", True)])
def test_gear_two_without_core_on_the_cpu_still_skips(monkeypatch, core):
    _state(monkeypatch, "focusing", core=core, prime=("cuda", True))
    assert cta._lifecycle_allows_audit() == (False, "core_not_on_cpu")


def test_gear_one_is_still_prime_auditing_core(monkeypatch):
    _state(monkeypatch, "awake", core=("cuda", True), prime=("cpu", True))
    ok, reason = cta._lifecycle_allows_audit()
    assert ok and cta.audit_roles(reason) == ("prime", "core")
    assert cta.audit_instructions() == cta._AUDIT_INSTRUCTIONS


class _Pool:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def forward_to_model(self, role, messages, **kw):
        self.calls.append((role, messages))
        return {"choices": [{"message": {"content": self.replies.pop(0)}}]}


def _run(monkeypatch, pool, cfg=None):
    notes = []
    monkeypatch.setattr(cta, "_claim_entry", lambda eid: True)
    monkeypatch.setattr(cta, "_lifecycle_allows_audit", lambda: (True, cta.CORE_AUDITS))
    monkeypatch.setattr(cta, "_maybe_emit_samvega", lambda **kw: None)
    import gaia_core.memory.journal as journal
    monkeypatch.setattr(journal, "annotate_entry", lambda eid, note, **kw: notes.append(note) or True)
    res = cta.run_cross_tier_audit_sync(
        user_input="Who wrote the poem?", thinking="", final_response="A fisherman from Leith.",
        journal_entry_id="cognition-2", model_pool=pool, config={"CROSS_TIER_AUDIT": cfg or {}})
    return res, notes


def test_in_gear_two_core_reads_prime_s_turn(monkeypatch):
    pool = _Pool("clean")
    res, notes = _run(monkeypatch, pool)
    role, msgs = pool.calls[0]
    assert role == "core" and res.clean
    assert msgs[0]["content"].startswith("You are Core") and "examine Prime's work" in msgs[0]["content"]
    assert "PRIME'S FINAL RESPONSE:\nA fisherman from Leith." in msgs[1]["content"]
    assert notes[0].startswith("Cross-tier audit (clean, Core)")


def test_the_gear_two_audit_can_be_turned_off(monkeypatch):
    pool = _Pool()
    res, _ = _run(monkeypatch, pool, {"audit_in_focusing": False})
    assert res.skipped_reason == "audit_in_focusing_off" and pool.calls == []
