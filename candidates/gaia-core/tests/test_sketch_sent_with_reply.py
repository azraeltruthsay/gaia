"""A drawing she makes goes with her reply (2027-01-02)."""
from gaia_common.utils import pages
from gaia_common.utils.domain_tools import DOMAIN_TOOLS

from gaia_core.utils import tool_images as ti


def _png(path):
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    return path


def test_a_drawing_becomes_a_page(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_TOOL_IMAGE_ROOTS", str(tmp_path))
    f = _png(tmp_path / "20270102T051751_928679.png")
    out = ti.picture_pages("sketch", "draw", {"ok": True, "path": str(f)})
    assert out == [{"id": "20270102T051751_928679", "title": "sketch",
                    "filename": "20270102T051751_928679.png", "path": str(f)}]


def test_only_a_drawing(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_TOOL_IMAGE_ROOTS", str(tmp_path))
    f = _png(tmp_path / "a.png")
    assert ti.picture_pages("sketch", "list", {"path": str(f)}) == []
    assert ti.picture_pages("web", "fetch", {"path": str(f)}) == []
    assert ti.picture_pages("sketch", "draw", {"image": "data:image/png;base64,iVBORw0KGgo="}) == []


def test_gaia_web_accepts_a_sketch_file(tmp_path):
    sk, pg, other = tmp_path / "sketches", tmp_path / "pages", tmp_path / "elsewhere"
    for d in (sk, pg, other):
        d.mkdir()
    ok = _png(sk / "a.png")
    bad = _png(other / "b.png")
    assert pages.page_file({"path": str(ok)}, base=pg, sketches=sk) == ok.resolve()
    assert pages.page_file({"path": str(bad)}, base=pg, sketches=sk) is None
    assert pages.page_file({"path": str(sk / ".." / "elsewhere" / "b.png")}, base=pg, sketches=sk) is None


def test_the_tool_says_what_it_is():
    d = DOMAIN_TOOLS["sketch"]["description"]
    assert "basic math vector art" in d and "Stable Diffusion" in d and "sent with your reply" in d
