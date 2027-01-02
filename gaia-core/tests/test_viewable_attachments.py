"""Only what Core can open goes to her as a picture (2027-01-02)."""
import base64
import io

from PIL import Image

from gaia_core.utils.tool_images import unviewable_note, viewable


def _img(fmt):
    b = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 200, 30)).save(b, format=fmt)
    return b.getvalue()


def test_png_and_jpeg_go_as_they_are(tmp_path):
    for fmt, ext in (("PNG", "png"), ("JPEG", "jpg"), ("GIF", "gif"), ("BMP", "bmp")):
        p = tmp_path / f"a.{ext}"
        p.write_bytes(_img(fmt))
        assert viewable(str(p)) == str(p)


def test_webp_becomes_png(tmp_path):
    p = tmp_path / "a.webp"
    p.write_bytes(_img("WEBP"))
    out = viewable(str(p))
    assert out.startswith("data:image/png;base64,")
    assert base64.b64decode(out.split(",", 1)[1]).startswith(b"\x89PNG")


def test_data_uri(tmp_path):
    uri = "data:image/webp;base64," + base64.b64encode(_img("WEBP")).decode()
    assert viewable(uri).startswith("data:image/png;base64,")
    png = "data:image/png;base64," + base64.b64encode(_img("PNG")).decode()
    assert viewable(png) == png


def test_svg_and_junk_are_not_pictures(tmp_path):
    p = tmp_path / "palette.svg"
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg"><rect fill="#7C30B7"/></svg>')
    assert viewable(str(p)) is None
    assert viewable(str(tmp_path / "missing.png")) is None
    assert viewable("http://example.com/a.png") is None


def test_the_note_names_them():
    assert unviewable_note(["palette.svg"]) == (
        "(Attached, in a format that can't be shown to you as a picture: palette.svg.)")
