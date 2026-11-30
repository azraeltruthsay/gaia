"""2026-11-30: advice asked for is hers; a lookup doesn't correct it."""
import pytest

from gaia_core.cognition.samvega_amend import asks_view


@pytest.mark.parametrize("q", [
    "My plan is to use the identity tiers and the core identity to essentially inoculate the "
    "system against such attacks. Do you think this will work?",
    "What would you suggest for protecting the system?",
    "Should we add approval gates to the shell tool?",
    "How would you defend against prompt injection?",
    "Is it a good idea to bake identity into the weights?",
    "What's your take on least privilege here?",
])
def test_asks_view(q):
    assert asks_view(q)


@pytest.mark.parametrize("q", [
    "What is the boiling point of water at sea level?",
    "Who won the 2024 election?",
    "What's the latest news on NASA's Artemis program?",
    "How does a heat pump work?",
    "When was the Eiffel Tower built?",
])
def test_fact_questions_are_not_views(q):
    assert not asks_view(q)
