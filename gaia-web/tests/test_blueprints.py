"""Tests for blueprint API endpoints."""

import json

import pytest

# rdq1: blueprints are built from the generated inventory + intent
_INVENTORY = {
    "services": {"test-service": {
        "role": "Test Service", "purpose": "testing", "image": "", "_port": 9999,
        "code": [], "volumes": [],
        "routes": [{"method": "get", "path": "/health", "handler": "health"}]}},
    "calls": [],
    "health": {},
}


@pytest.fixture
def tmp_blueprints(tmp_path, monkeypatch):
    """A temp blueprints root with a generated inventory; point the env var at it."""
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated" / "inventory.json").write_text(json.dumps(_INVENTORY))
    monkeypatch.setenv("GAIA_BLUEPRINTS_ROOT", str(tmp_path))
    yield tmp_path


def test_list_blueprints(client, tmp_blueprints):
    resp = client.get("/api/blueprints")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) >= 1
    entry = next(e for e in data if e["id"] == "test-service")
    assert entry["role"] == "Test Service"
    assert entry["genesis"] is False
    assert "interface_count" in entry


def test_graph_returns_topology(client, tmp_blueprints):
    resp = client.get("/api/blueprints/graph?include_candidates=true")
    assert resp.status_code == 200
    data = resp.json()
    assert "nodes" in data
    assert "edges" in data
    assert "blueprint_count" in data
    assert data["blueprint_count"] >= 1
    node_ids = [n["id"] for n in data["nodes"]]
    assert "test-service" in node_ids


def test_get_blueprint_detail(client, tmp_blueprints):
    resp = client.get("/api/blueprints/test-service?candidate=true")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "test-service"
    assert data["role"] == "Test Service"
    assert "interfaces" in data
    assert len(data["interfaces"]) == 1


def test_get_blueprint_detail_auto_fallback(client, tmp_blueprints):
    """With no candidate param, the generated blueprint is returned."""
    resp = client.get("/api/blueprints/test-service")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "test-service"


def test_get_blueprint_markdown(client, tmp_blueprints):
    resp = client.get("/api/blueprints/test-service/markdown")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/markdown")
    text = resp.text
    assert "test-service" in text
    assert "Test Service" in text


def test_get_missing_blueprint_404(client, tmp_blueprints):
    resp = client.get("/api/blueprints/nonexistent")
    assert resp.status_code == 404


def test_dashboard_redirect(client):
    resp = client.get("/dashboard", follow_redirects=False)
    assert resp.status_code == 307
    assert "/static/index.html" in resp.headers.get("location", "")


def test_root_serves_dashboard(client):
    """Root / now serves the Mission Control dashboard HTML."""
    resp = client.get("/")
    assert resp.status_code == 200
    # Should be HTML content, not JSON
    content_type = resp.headers.get("content-type", "")
    assert "text/html" in content_type
