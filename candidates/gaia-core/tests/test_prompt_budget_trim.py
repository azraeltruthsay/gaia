"""bmiu: the system prompt budget trim warned "Trimming." and removed nothing,
because it searched parts for strings the builder no longer wrote. Sections
are now tagged where they are appended (TrimSection) and the trim walks that
enum. Pins that an over-budget prompt loses its least important sections
first and keeps the protected ones.
"""

import pytest

from gaia_common.protocols.cognition_packet import (
    Cheatsheet, CognitionPacket, Content, DataField, Intent, TimelineEvent)
from gaia_core.utils import prompt_builder
from gaia_core.utils.prompt_builder import TrimSection, trim_to_budget, trimmable


def _words(s):
    return len(s.split())


def test_trim_drops_lowest_sections_first_and_stops_when_it_fits():
    parts = [
        "identity " * 10,
        trimmable(TrimSection.CIL_GROUNDING, "grounding " * 10),
        "here-and-now " * 10,
        trimmable(TrimSection.CONVERSATION_TIMELINE, "timeline " * 30),
        trimmable(TrimSection.CHEATSHEETS, "cheat " * 5),
    ]
    kept, removed = trim_to_budget(parts, budget=35, count=_words)
    assert [s for s, _ in removed] == [TrimSection.CONVERSATION_TIMELINE]
    assert removed[0][1] == 30
    assert "timeline" not in " ".join(kept)
    # Fits after the timeline, so the higher sections stay.
    assert any("grounding" in p for p in kept) and any("cheat" in p for p in kept)


def test_trim_never_drops_untagged_parts():
    parts = ["identity " * 50, trimmable(TrimSection.WORLD_STATE, "world " * 50), "safety " * 50]
    kept, removed = trim_to_budget(parts, budget=10, count=_words)
    assert [s for s, _ in removed] == [TrimSection.WORLD_STATE]
    assert kept == [parts[0], parts[2]]


def test_under_budget_is_untouched():
    parts = ["a", trimmable(TrimSection.CHEATSHEETS, "b")]
    assert trim_to_budget(parts, budget=100, count=_words) == (parts, [])


@pytest.fixture
def _offline(monkeypatch):
    from gaia_common.utils import self_model
    monkeypatch.setattr(self_model, "minds", lambda facts=None: {
        "Prime": {"weights": "Prime-test", "name": "Qwen3-VL-8B", "device": "GPU", "live": True},
        "Core": {"weights": "Core-test", "name": "Google's Gemma 4", "device": "CPU", "live": True}})
    from gaia_core.utils import temporal_context
    monkeypatch.setattr(temporal_context, "build_temporal_context",
                        lambda **kw: "[Here & Now] marker-here-and-now")


def _over_budget_packet():
    p = CognitionPacket(
        content=Content(original_prompt="Explain how tide pools form along rocky coasts.",
                        data_fields=[DataField(key="cil_grounding", value={
                            "Tide pools": {"snippet": "marker-grounding rock basins hold water",
                                           "path": "/knowledge/tides.md"}})]),
        intent=Intent(user_intent="question"))
    p.header.model.name = "core"
    p.content.timeline = [
        TimelineEvent(timestamp=f"2026-01-01T10:{i % 60:02d}:00", event_type="speaking_start",
                      content="the quick brown fox jumps over the lazy dog " * 3)
        for i in range(120)]
    p.context.cheatsheets = [Cheatsheet(title=f"sheet {i}", pointer="p") for i in range(3)]
    return p


def test_built_prompt_over_budget_trims_timeline_keeps_protected(_offline, monkeypatch):
    monkeypatch.setenv("PROMPT_BUDGET_TRIM", "1")
    calls = []

    def spy(parts, budget, count=None):
        kept, removed = trim_to_budget(parts, budget, count)
        calls.append((budget, [s for s, _ in removed]))
        return kept, removed
    monkeypatch.setattr(prompt_builder, "trim_to_budget", spy)
    system = prompt_builder.build_from_packet(_over_budget_packet())[0]["content"]
    # The timeline goes first; what else is trimmed depends on the cheatsheets
    # and code index on disk (the candidate container has real ones).
    assert len(calls) == 1 and calls[0][0] == 2000
    assert calls[0][1][0] == TrimSection.CONVERSATION_TIMELINE
    assert "CONVERSATION TIMELINE" not in system
    # Protected: identity, the Here & Now block, the task instruction.
    assert "GAIA" in system
    assert "marker-here-and-now" in system
    assert "Respond directly to the user's latest request" in system
    # Higher sections stay once it fits.
    assert "marker-grounding" in system
    assert prompt_builder.count_tokens(system) <= 2000


def test_trim_ships_off(_offline, monkeypatch):
    monkeypatch.delenv("PROMPT_BUDGET_TRIM", raising=False)
    calls = []
    monkeypatch.setattr(prompt_builder, "trim_to_budget",
                        lambda *a, **k: calls.append(a) or (a[0], []))
    system = prompt_builder.build_from_packet(_over_budget_packet())[0]["content"]
    assert calls == []
    assert "CONVERSATION TIMELINE" in system
