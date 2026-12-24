"""Tests for terminal endpoints."""

import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from gaia_web import edge_auth
from gaia_web.main import app

client = TestClient(app)
TOKEN = "made-up-operator-token-for-tests-0123456789abcdef"


def _mock_container(name, status="running", image_tag="localhost:5000/test:local", mounts=None):
    """Create a mock Docker container."""
    c = MagicMock()
    c.name = name
    c.status = status
    c.image.tags = [image_tag]
    c.attrs = {"Mounts": mounts or []}
    return c


@pytest.fixture
def terminal_on(tmp_path):
    tok = tmp_path / "token"
    tok.write_text(TOKEN)
    with patch.dict(os.environ, {"TERMINAL_ENABLED": "1", "WEB_OPERATOR_TOKEN_FILE": str(tok)}):
        yield


def _ws_headers(origin="http://localhost:6414", host="localhost:6414", session=True):
    h = {"host": host}
    if origin:
        h["origin"] = origin
    if session:
        h["cookie"] = f"{edge_auth.COOKIE}={edge_auth.make_session(TOKEN)}"
    return h


def _refused(path, headers):
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(path, headers=headers) as ws:
            ws.receive_json()
    return exc.value.code


@pytest.fixture(autouse=True)
def _terminal_on_for_listing(request, tmp_path):
    if request.cls is TestContainerListing:
        with patch.dict(os.environ, {"TERMINAL_ENABLED": "1"}):
            yield
    else:
        yield


class TestContainerListing:
    @patch("gaia_web.routes.terminal.docker")
    def test_list_gaia_containers(self, mock_docker):
        mock_client = MagicMock()
        mock_docker.from_env.return_value = mock_client
        mock_client.containers.list.return_value = [
            _mock_container("gaia-core", "running"),
            _mock_container("gaia-web", "running"),
            _mock_container("redis", "running"),  # non-gaia, should be excluded
        ]

        resp = client.get("/api/terminal/containers")
        assert resp.status_code == 200
        data = resp.json()
        names = [c["name"] for c in data]
        assert "gaia-core" in names
        assert "gaia-web" in names
        assert "redis" not in names

    @patch("gaia_web.routes.terminal.docker")
    def test_list_containers_includes_status(self, mock_docker):
        mock_client = MagicMock()
        mock_docker.from_env.return_value = mock_client
        mock_client.containers.list.return_value = [
            _mock_container("gaia-core", "running"),
            _mock_container("gaia-prime", "exited"),
        ]

        resp = client.get("/api/terminal/containers")
        assert resp.status_code == 200
        data = resp.json()
        statuses = {c["name"]: c["status"] for c in data}
        assert statuses["gaia-core"] == "running"
        assert statuses["gaia-prime"] == "exited"

    @patch("gaia_web.routes.terminal._get_client")
    def test_docker_unavailable(self, mock_get_client):
        mock_get_client.return_value = None

        resp = client.get("/api/terminal/containers")
        assert resp.status_code == 503
        assert "unavailable" in resp.json()["error"].lower()

    @patch("gaia_web.routes.terminal.docker")
    def test_list_omits_refused_containers(self, mock_docker):
        mock_client = MagicMock()
        mock_docker.from_env.return_value = mock_client
        sock = [{"Source": "/var/run/docker.sock", "Destination": "/var/run/docker.sock"}]
        mock_client.containers.list.return_value = [
            _mock_container("gaia-core"),
            _mock_container("gaia-mcp"),
            _mock_container("gaia-mcp-candidate"),
            _mock_container("gaia-orchestrator"),
            _mock_container("gaia-doctor-candidate"),
            _mock_container("gaia-web", mounts=sock),
        ]
        names = [c["name"] for c in client.get("/api/terminal/containers").json()]
        assert names == ["gaia-core"]


class TestTerminalGate:
    def test_listing_off_by_default(self):
        with patch.dict(os.environ, {"TERMINAL_ENABLED": "0"}):
            resp = client.get("/api/terminal/containers")
        assert resp.status_code == 403

    def test_ws_refused_when_off(self):
        with patch.dict(os.environ, {"TERMINAL_ENABLED": "0"}):
            assert _refused("/api/terminal/ws?container=gaia-core", _ws_headers()) == 1008

    def test_ws_refused_without_origin(self, terminal_on):
        assert _refused("/api/terminal/ws?container=gaia-core", _ws_headers(origin=None)) == 1008

    def test_ws_refused_from_other_origin(self, terminal_on):
        h = _ws_headers(origin="http://localhost:8000")
        assert _refused("/api/terminal/ws?container=gaia-core", h) == 1008
        h = _ws_headers(origin="https://site.example")
        assert _refused("/api/terminal/ws?container=gaia-core", h) == 1008

    def test_ws_refused_without_session(self, terminal_on):
        h = _ws_headers(session=False)
        assert _refused("/api/terminal/ws?container=gaia-core", h) == 1008

    @pytest.mark.parametrize("name", ["gaia-mcp", "gaia-orchestrator", "gaia-doctor",
                                      "gaia-doctor-candidate", "redis"])
    def test_ws_refuses_named_targets(self, terminal_on, name):
        assert _refused(f"/api/terminal/ws?container={name}", _ws_headers()) == 1008

    @patch("gaia_web.routes.terminal._get_client")
    def test_ws_refuses_socket_holder(self, mock_get_client, terminal_on):
        mc = MagicMock()
        mock_get_client.return_value = mc
        mc.containers.get.return_value = _mock_container(
            "gaia-web", mounts=[{"Source": "/var/run/docker.sock", "Destination": "/var/run/docker.sock"}])
        with client.websocket_connect("/api/terminal/ws?container=gaia-web", headers=_ws_headers()) as ws:
            assert "can't be opened" in ws.receive_json()["error"]
        mc.api.exec_create.assert_not_called()

    @patch("gaia_web.routes.terminal._get_client")
    def test_ws_accepted_with_session_and_origin(self, mock_get_client, terminal_on):
        mock_get_client.return_value = None
        with client.websocket_connect("/api/terminal/ws?container=gaia-core", headers=_ws_headers()) as ws:
            assert ws.receive_json() == {"error": "Docker unavailable"}
