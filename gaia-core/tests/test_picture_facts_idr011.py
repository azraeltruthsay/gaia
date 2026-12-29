"""idr0.1.1: the claim check marked her accurate description of her picture
'unverified' (it tried to re-run the draw). Her picture's saved spec says
what it shows; that is the evidence."""
import base64
import json
from types import SimpleNamespace as NS

import pytest

from gaia_core.cognition import finding_grounding as fg
from gaia_core.utils import tool_images as ti

_PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
SID = "20261228T000000_abcdef"
SPEC = {"background": "#2a3b4c", "field": {"type": "radial", "center": [0.5, 0.7]},
        "core": {"radius": 0.15, "color": "#1e2a3a", "spark": "#ffffff"}}


@pytest.fixture
def sketches(tmp_path, monkeypatch):
    d = tmp_path / "shared" / "sketches"
    d.mkdir(parents=True)
    monkeypatch.setenv("GAIA_TOOL_IMAGE_ROOTS", str(d))
    monkeypatch.setattr(fg, "_SKETCH_PATH", fg.re.compile(r"(" + fg.re.escape(str(d)) + r"/(\d{8}T\d{6}_[0-9a-f]{6})\.png)"))
    (d / f"{SID}.png").write_bytes(_PNG)
    (d / f"{SID}.json").write_text(json.dumps({"id": SID, "spec": SPEC, "used": SPEC}))
    ti._SEEN.clear()
    return d


def test_the_turn_s_picture_is_described_from_its_spec(sketches):
    facts = fg.picture_facts(f'{{"ok": true, "image": "{sketches}/{SID}.png"}}')
    assert facts.startswith(f"[what her picture {SID} shows]")
    assert "radiating from a centre" in facts and "small white dot" in facts and "Nothing else is drawn" in facts


def test_a_later_turn_uses_the_picture_she_saw_in_this_conversation(sketches):
    ti.remember_seen("conv-1", str(sketches / f"{SID}.png"))
    assert "small white dot" in fg.picture_facts("", "conv-1")
    assert fg.picture_facts("", "conv-2") == ""


def test_no_picture_or_no_record_gives_nothing(sketches):
    assert fg.picture_facts("no picture here") == ""
    (sketches / f"{SID}.json").unlink()
    assert fg.picture_facts(f"{sketches}/{SID}.png") == ""


def test_turn_evidence_carries_the_picture_facts(sketches):
    out = {"ok": True, "id": SID, "image": f"{sketches}/{SID}.png"}
    pkt = NS(content=NS(data_fields=[]), header=NS(session_id="conv-1"),
             tool_routing=NS(execution_result=NS(output=out)))
    ev = fg.turn_evidence(pkt)
    assert "small white dot" in ev and fg.has_lookup(ev)


def test_a_long_lookup_first_doesnt_push_the_picture_out(sketches):
    out = {"ok": True, "id": SID, "image": f"{sketches}/{SID}.png"}
    long = NS(key="web_grounding", value="x " * 4000)
    pkt = NS(content=NS(data_fields=[long]), header=NS(session_id="conv-1"),
             tool_routing=NS(execution_result=NS(output=out)))
    ev = fg.turn_evidence(pkt)
    assert ev.startswith(fg.PICTURE_MARK) and "small white dot" in ev
