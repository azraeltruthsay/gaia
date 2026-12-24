"""tl1p.3: gaia-web serves the face she chose, for Studio."""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gaia_web.routes import face


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "FACE_FILE", tmp_path / "face.json")
    app = FastAPI()
    app.include_router(face.router)
    return TestClient(app), tmp_path / "face.json"


def test_no_face_yet_is_a_404_marked_placeholder(client):
    c, _ = client
    r = c.get("/api/face")
    assert r.status_code == 404 and r.json()["placeholder"] is True


def test_her_chosen_face_is_served(client):
    c, f = client
    spec = {"seed": 3, "field": {"type": "vortex"}}
    f.write_text(json.dumps({"sketch_id": "20261224T010203_a1b2c3", "title": "t", "spec": spec,
                             "set_at": "2026-12-24T01:02:03Z"}))
    r = c.get("/api/face").json()
    assert r["placeholder"] is False and r["spec"] == spec and r["sketch_id"].endswith("a1b2c3")


@pytest.mark.parametrize("body", ["{nope", json.dumps({"spec": "x"}), json.dumps([1])])
def test_an_unreadable_face_is_a_503(client, body):
    c, f = client
    f.write_text(body)
    assert c.get("/api/face").status_code == 503
