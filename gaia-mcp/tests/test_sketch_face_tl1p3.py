"""tl1p.3: she chooses one of her sketches as her face; others can't choose it for her."""
import json

import pytest

pytest.importorskip("PIL")
from gaia_mcp import sketch_tools as st  # noqa: E402

SPEC = {"size": [120, 80], "seed": 5, "field": {"type": "spiral"}, "particles": {"count": 30, "steps": 20}}


@pytest.fixture(autouse=True)
def _dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "SKETCH_DIR", tmp_path / "sketches")
    monkeypatch.setattr(st, "FACE_FILE", tmp_path / "face" / "face.json")
    return tmp_path


def test_no_face_yet_says_a_placeholder_stands_in():
    r = st.sketch_face({}, chooser="person")
    assert r["ok"] and r["face"] is None and "placeholder" in r["text"]


def test_she_chooses_a_sketch_and_it_becomes_her_face(_dirs):
    sid = st.sketch_draw({"spec": SPEC, "title": "morning"})["id"]
    r = st.sketch_face({"id": sid}, chooser="background")
    assert r["ok"] and r["changed"] and r["face"]["sketch_id"] == sid
    face = json.loads((_dirs / "face" / "face.json").read_text())
    assert face["spec"] == SPEC and face["title"] == "morning" and face["previous"] is None
    # asking which face she has is open to anyone
    assert st.sketch_face({}, chooser="person")["face"]["sketch_id"] == sid


def test_a_new_choice_remembers_the_last_one():
    a = st.sketch_draw({"spec": SPEC})["id"]
    b = st.sketch_draw({"spec": {**SPEC, "seed": 6}})["id"]
    st.sketch_face({"id": a}, chooser="operator")
    assert st.sketch_face({"id": b}, chooser="operator")["face"]["previous"] == a


@pytest.mark.parametrize("chooser", ["person", "missing", "malformed", ""])
def test_no_one_else_changes_her_face(_dirs, chooser):
    sid = st.sketch_draw({"spec": SPEC})["id"]
    r = st.sketch_face({"id": sid}, chooser=chooser)
    assert r["ok"] and r["changed"] is False
    assert not (_dirs / "face" / "face.json").exists()


def test_bad_ids_say_why():
    assert "unknown" in st.sketch_face({"id": "../x"}, chooser="background")["error"]
    assert "no sketch" in st.sketch_face({"id": "20261224T000000_abcdef"}, chooser="background")["error"]
