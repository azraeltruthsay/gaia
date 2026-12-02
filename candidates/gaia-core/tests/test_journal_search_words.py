"""wdzh: the journal's keyword search matched substrings of every word.

"What is the boiling point of tungsten?" matched any entry with "what", "the"
or "checkpoint" in it, and "tungsten?" kept its "?" so the one word that
mattered matched nothing. Two sleep-cycle entries came back as grounding.
"""

from gaia_core.memory import journal
from gaia_core.memory.journal import JournalEntry


def _entry(i, body, tags=()):
    return JournalEntry(id=f"2026-12-01-00{i}", date="2026-12-01T10:00:00+00:00",
                        significance=3, tags=list(tags), body=body, context="self")


def _search(monkeypatch, entries, q):
    monkeypatch.setattr(journal, "list_entries", lambda **kw: entries)
    return [e.id for e, _ in journal.search_entries(q, k=5)]


def test_common_words_and_substrings_match_nothing(monkeypatch):
    sleep = _entry(1, "What a morning. The system wrote a checkpoint and the voice kept dropping out.")
    assert _search(monkeypatch, [sleep], "What is the boiling point of tungsten?") == []


def test_content_words_match_with_punctuation_stripped(monkeypatch):
    t = _entry(2, "Azrael asked about tungsten and its boiling point.")
    other = _entry(3, "The voice kept dropping out.")
    assert _search(monkeypatch, [other, t], "What is the boiling point of tungsten?") == ["2026-12-01-002"]


def test_tags_and_dates_still_count(monkeypatch):
    e = _entry(4, "A quiet day.", tags=["sleep-cycle"])
    assert _search(monkeypatch, [e], "the sleep-cycle on 2026-12-01") == ["2026-12-01-004"]
