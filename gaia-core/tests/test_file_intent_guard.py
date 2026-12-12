"""2026-12-11: "Save scumming for victory!" became a write_file intent and a
file write: the file guard counted the verb "save" as a file mention."""
import pytest

from gaia_core.cognition.nlu.intent_detection import _keyword_intent_classify, _mentions_file_like_action


@pytest.mark.parametrize("text", [
    "Save scumming for victory!",
    "Write me a poem about rain",
    "save the best for last",
    "open to suggestions",
    "read the room, GAIA",
])
def test_verbs_alone_are_not_a_file(text):
    assert not _mentions_file_like_action(text)
    assert _keyword_intent_classify(text) not in {"read_file", "write_file"}


@pytest.mark.parametrize("text,intent", [
    ("save this to notes.md", "write_file"),
    ("write to the file at /tmp/out.txt", "write_file"),
    ("read the log from yesterday", "read_file"),
    ("open config.yaml", "read_file"),
])
def test_real_file_requests_still_classified(text, intent):
    assert _keyword_intent_classify(text) == intent
