"""evpl: Prime's system prompt held the clock ~400 tokens in ("Current
time: 14:52") and the World State ("Clock:", "Changes (last hour)") ~780 in.
The minute changed between turns, and gaia_cpp reuses KV in 512-token steps
from the first token that differs: two turns two minutes apart reused 0 of
~1700 tokens. The clock now comes last."""
import time


def _packet(clock):
    from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
    ws = f"Clock: 2026-12-26 {clock} UTC\nBody: running easy\nChanges (last hour): none"
    return CognitionPacket(
        content=Content(original_prompt="Which plant flowers longest?", data_fields=[DataField(
            key="world_state_snapshot", type="text", source="test", value=ws)]),
        intent=Intent(user_intent="question"))


def _system(monkeypatch, clock):
    from gaia_core.utils import prompt_builder
    real = time.strftime
    monkeypatch.setattr(time, "strftime", lambda f, t=None: f"2026-12-26 {clock} UTC"
                        if "%H:%M" in f else (real(f, t) if t else real(f)))
    return prompt_builder.build_from_packet(_packet(clock))[0]["content"]


def test_two_turns_a_minute_apart_differ_only_at_the_end(monkeypatch):
    a, b = _system(monkeypatch, "14:52"), _system(monkeypatch, "14:54")
    first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    tail = a[a.rfind("\n\n") + 2:] if "World State" not in a else a[a.rfind("World State"):]
    assert first >= len(a) - len(tail) - 1, (first, len(a), a[first - 80:first + 40])
    assert "14:52" in tail


def test_she_still_has_the_time(monkeypatch):
    assert "14:52" in _system(monkeypatch, "14:52")
