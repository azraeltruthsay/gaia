"""rdq1.7: read-only picks skip the LLM review; anything that changes
something, or that only Azrael may ask for, is still reviewed."""

import pytest

from gaia_core.cognition.tool_selector import is_read_only


@pytest.mark.parametrize("tool,params", [
    ("file", {"action": "read", "path": "/knowledge/x.md"}),
    ("file", {"action": "list", "path": "/sandbox"}),
    ("web", {"action": "search", "query": "mars rover"}),
    ("introspect", {"action": "world"}),
    ("palace", {"action": "recall", "query": "x"}),
    ("knowledge", {"action": "query", "query": "x"}),
])
def test_reads_skip_review(tool, params):
    assert is_read_only(tool, params)


@pytest.mark.parametrize("tool,params", [
    ("file", {"action": "write", "path": "/sandbox/a", "content": "x"}),
    ("shell", {"action": "run", "command": "ls"}),
    ("discord", {"action": "post", "message": "hi"}),
    ("study", {"action": "train", "adapter_name": "x"}),
    ("palace", {"action": "store", "text": "x"}),
    ("issue", {"action": "file", "title": "x"}),
    ("knowledge", {"action": "add", "text": "x"}),
    ("file", {}),                       # no action: can't tell
    ("read_file", {"path": "/x"}),      # legacy name: reviewed
    ("nonsense", {"action": "read"}),
])
def test_everything_else_is_reviewed(tool, params):
    assert not is_read_only(tool, params)
