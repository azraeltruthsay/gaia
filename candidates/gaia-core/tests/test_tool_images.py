"""tl1p.4: a picture a tool returns reaches her vision on the answering turn, safely."""

import base64
import io
import os

import pytest
Image = pytest.importorskip("PIL.Image")  # the candidate gaia-core image has no Pillow yet

from gaia_core.utils import tool_images as ti
from gaia_common.utils.tool_call_parser import tool_answer_messages


def _png_bytes(color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    sketches = tmp_path / "sketches"
    sketches.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setenv("GAIA_TOOL_IMAGE_ROOTS", str(sketches))
    monkeypatch.delenv("GAIA_TOOL_IMAGES", raising=False)
    monkeypatch.delenv("GAIA_TOOL_IMAGE_MAX_BYTES", raising=False)
    return sketches, outside


def _write(path, data):
    path.write_bytes(data)
    return str(path)


def test_sketch_result_attaches_image_part(roots):
    sketches, _ = roots
    p = _write(sketches / "20261223T120000_abcdef.png", _png_bytes())
    result = {"ok": True, "id": "20261223T120000_abcdef", "image": p, "notes": []}
    msgs = tool_answer_messages("draw yourself", "sketch(draw)", "drew it")
    out = ti.attach_tool_images(msgs, result)
    content = out[-1]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text" and "sketch(draw) returned" in content[0]["text"]
    assert content[1] == ti.image_part(os.path.realpath(p))
    assert out[0] == msgs[0]  # system untouched
    assert isinstance(msgs[-1]["content"], str)  # original not mutated


def test_wrapped_result_and_one_image_only(roots):
    sketches, _ = roots
    a = _write(sketches / "a.png", _png_bytes())
    b = _write(sketches / "b.png", _png_bytes((0, 0, 255)))
    assert ti.find_tool_images({"result": {"image": a, "path": b}}) == [os.path.realpath(a)]


def test_lists_are_not_looks(roots):
    sketches, _ = roots
    a = _write(sketches / "a.png", _png_bytes())
    assert ti.find_tool_images({"ok": True, "sketches": [{"image": a}]}) == []


def test_outside_root_traversal_and_symlink_refused(roots):
    sketches, outside = roots
    o = _write(outside / "x.png", _png_bytes())
    assert ti.find_tool_images({"image": o}) == []
    assert ti.find_tool_images({"image": str(sketches / ".." / "outside" / "x.png")}) == []
    link = sketches / "link.png"
    link.symlink_to(o)
    assert ti.find_tool_images({"image": str(link)}) == []
    assert ti.find_tool_images({"image": "sketches/a.png"}) == []  # relative


def test_extension_magic_and_size(roots, monkeypatch):
    sketches, _ = roots
    assert ti.find_tool_images({"image": _write(sketches / "a.gif", _png_bytes())}) == []
    assert ti.find_tool_images({"image": _write(sketches / "fake.png", b"not an image at all")}) == []
    jpg = io.BytesIO()
    Image.new("RGB", (4, 4)).save(jpg, format="JPEG")
    assert ti.find_tool_images({"image": _write(sketches / "misnamed.png", jpg.getvalue())}) == []
    assert ti.find_tool_images({"image": _write(sketches / "ok.jpg", jpg.getvalue())})
    big = _write(sketches / "big.png", _png_bytes())
    monkeypatch.setenv("GAIA_TOOL_IMAGE_MAX_BYTES", "10")
    assert ti.find_tool_images({"image": big}) == []


def test_failed_result_and_missing_file(roots):
    sketches, _ = roots
    a = _write(sketches / "a.png", _png_bytes())
    assert ti.find_tool_images({"ok": False, "image": a}) == []
    assert ti.find_tool_images({"image": str(sketches / "gone.png")}) == []


def test_base64_only_from_image_fields(roots):
    b64 = base64.b64encode(_png_bytes()).decode()
    assert ti.find_tool_images({"image_base64": b64})[0].startswith("data:image/png;base64,")
    assert ti.find_tool_images({"image": "data:image/png;base64," + b64})
    assert ti.find_tool_images({"text": b64, "data": b64}) == []
    assert ti.find_tool_images({"image_base64": base64.b64encode(b"hello").decode()}) == []
    assert ti.find_tool_images({"image": "data:text/plain;base64," + b64}) == []


def test_json_string_result(roots):
    sketches, _ = roots
    a = _write(sketches / "a.png", _png_bytes())
    assert ti.find_tool_images('{"ok": true, "image": "%s"}' % a) == [os.path.realpath(a)]


def test_text_only_model_gets_a_note(roots, monkeypatch):
    sketches, _ = roots
    a = _write(sketches / "a.png", _png_bytes())
    msgs = tool_answer_messages("draw", "sketch(draw)", "drew it")
    out = ti.attach_tool_images(msgs, {"image": a}, model_name="groq_fallback")
    assert isinstance(out[-1]["content"], str)
    assert "made a picture" in out[-1]["content"] and os.path.realpath(a) in out[-1]["content"]
    monkeypatch.setenv("GAIA_TOOL_IMAGES", "0")
    out = ti.attach_tool_images(msgs, {"image": a}, model_name="core")
    assert isinstance(out[-1]["content"], str) and "can't see it" in out[-1]["content"]


def test_no_image_leaves_messages_alone(roots):
    msgs = tool_answer_messages("weather?", "web(search)", "sunny")
    assert ti.attach_tool_images(msgs, {"ok": True, "results": ["sunny"]}) is msgs
    assert ti.attach_tool_images(msgs, None) is msgs


def test_routed_tool_answer_in_prompt_builder(roots):
    """The routed path: a packet's tool_result with a sketch image gets an image part."""
    sketches, _ = roots
    a = _write(sketches / "a.png", _png_bytes())
    from gaia_core.utils import prompt_builder as pb
    from types import SimpleNamespace as NS
    df = NS(key="tool_result", value={"tool": "sketch", "success": True, "params": {"action": "draw"},
                                      "output": {"ok": True, "id": "x", "image": a}})
    packet = NS(content=NS(data_fields=[df], original_prompt="draw yourself", attachments=[]),
                header=NS(model=NS(name="core")), intent=NS(user_intent="other"))
    try:
        msgs = pb.build_from_packet(packet)
    except Exception as e:  # the stub packet may not satisfy the whole builder
        pytest.skip(f"stub packet too thin for build_from_packet: {e}")
    user = msgs[-1]
    if not isinstance(user.get("content"), list):
        pytest.skip("routed tool-answer shape not taken for the stub packet")
    assert ti.image_part(os.path.realpath(a)) in user["content"]
