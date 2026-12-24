"""tl1p.2: she draws a picture, finds it again, and revises from it."""
import json

import pytest

pytest.importorskip("PIL")
from gaia_mcp import sketch_tools as st  # noqa: E402

SPEC = {"size": [160, 110], "seed": 2, "field": {"type": "vortex"}, "particles": {"count": 60, "steps": 40}}


@pytest.fixture(autouse=True)
def _dir(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "SKETCH_DIR", tmp_path)
    return tmp_path


def test_draw_saves_the_picture_and_her_spec(_dir):
    r = st.sketch_draw({"spec": SPEC, "title": "first light"})
    assert r["ok"] and r["size"] == [160, 110]
    assert (_dir / f"{r['id']}.png").exists()
    rec = json.loads((_dir / f"{r['id']}.json").read_text())
    assert rec["spec"] == SPEC and rec["title"] == "first light"


def test_a_spec_as_json_text_works_and_bad_input_says_why():
    assert st.sketch_draw({"spec": json.dumps(SPEC)})["ok"]
    assert "JSON" in st.sketch_draw({"spec": "{nope"})["error"]
    assert not st.sketch_draw({"spec": [1, 2]})["ok"]


def test_list_and_show_find_it_again_and_revisions_link_back():
    a = st.sketch_draw({"spec": SPEC})
    b = st.sketch_draw({"spec": {**SPEC, "glow": 0.8}, "revises": a["id"]})
    ids = [s["id"] for s in st.sketch_list({})["sketches"]]
    assert a["id"] in ids and b["id"] in ids
    shown = st.sketch_show({"id": b["id"]})
    assert shown["ok"] and shown["revises"] == a["id"] and shown["used"]["glow"] == 0.8


def test_show_refuses_paths():
    assert not st.sketch_show({"id": "../../etc/passwd"})["ok"]
