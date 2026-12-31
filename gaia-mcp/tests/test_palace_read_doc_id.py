"""9yd2: asked to read her new core document, she sent palace(read) with
doc_id; the name was ignored, the shelf summary came back, and she said the
document wasn't there."""
import pytest

from gaia_mcp import tools


class _Palace:
    def read(self, **kw):
        return kw


@pytest.mark.parametrize("key", ["doc", "doc_id", "id", "doc_name"])
def test_her_names_for_the_document_are_read(monkeypatch, key):
    monkeypatch.setattr(tools, "_get_palace", lambda: _Palace())
    assert tools._palace_read_impl({key: "continuity", "wing": "library"})["doc"] == "continuity"
