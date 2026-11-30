"""2026-11-30: a topic that matched a document isn't a request for the document."""
import pytest

from gaia_common.utils.founding_docs import names_a_document


@pytest.mark.parametrize("text", [
    "What does your constitution say about honesty?",
    "Read Article XIV to me",
    "Can you review your blueprints?",
    "What do you think of the Samvega spec?",
    "Tell me about the Tiers of Cognition",
])
def test_names_a_document(text):
    assert names_a_document(text)


@pytest.mark.parametrize("text", [
    "How does your self-repair actually work? What happens when one of your services crashes?",
    "How many containers run you?",
    "Are you conscious?",
    "",
])
def test_topic_only(text):
    assert not names_a_document(text)
