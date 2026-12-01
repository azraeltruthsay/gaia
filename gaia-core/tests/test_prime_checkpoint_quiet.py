"""With nothing in progress, the checkpoint says so instead of asking the
model to introspect on nothing (it invented 'Elara' and a 'gatekeeper
refactor', 2026-12-01)."""
from types import SimpleNamespace

from gaia_core.cognition.prime_checkpoint import PrimeCheckpointManager


class Boom:
    def get_model_for_role(self, role):
        raise AssertionError("no model call when nothing was in progress")


def test_nothing_in_progress_writes_a_plain_checkpoint(tmp_path):
    m = PrimeCheckpointManager(SimpleNamespace(SHARED_DIR=str(tmp_path)))
    text = m._generate_checkpoint(None, Boom())
    assert "No conversation was in progress" in text and "Session:** none" in text


def test_a_real_turn_still_uses_the_model(tmp_path):
    m = PrimeCheckpointManager(SimpleNamespace(SHARED_DIR=str(tmp_path)))
    pkt = SimpleNamespace(header=SimpleNamespace(session_id="discord_dm_1", persona=None),
                          content=SimpleNamespace(original_prompt="How's the scanner plan?"))
    calls = []
    m._generate_with_llm = lambda llm, ctx: calls.append(ctx) or "x"

    class Pool:
        def get_model_for_role(self, role):
            return object()
    m._generate_checkpoint(pkt, Pool())
    assert calls and calls[0]["session_id"] == "discord_dm_1"
