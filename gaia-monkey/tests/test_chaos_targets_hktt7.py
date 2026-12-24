"""hktt.7 / audit S16: drills touch candidates only, unless the operator's env says so."""
import pytest

from gaia_monkey import chaos_engine as ce, main, meditation_controller as mc


@pytest.mark.parametrize("name,ok", [
    ("gaia-core-candidate", True), ("gaia-mcp-candidate", True),
    ("gaia-core", False), ("gaia-web", False), ("gaia-mcp", False), ("not-a-service", False), (None, False),
])
def test_target_problem(name, ok):
    assert (ce.target_problem(name) is None) is ok


def test_operator_flag_allows_production(monkeypatch):
    monkeypatch.setenv("MONKEY_ALLOW_PRODUCTION_DRILLS", "1")
    assert ce.target_problem("gaia-core") is None


def test_container_drill_never_stops_production(shared, monkeypatch):
    calls = []
    monkeypatch.setattr(ce.subprocess, "run", lambda cmd, **k: calls.append(cmd))
    monkeypatch.setattr(ce, "check_health", lambda n, u: True)
    mc.enter(["gaia-core"])
    out = ce.run_container_drill(["gaia-core", "gaia-web"])
    assert not calls
    assert all(r["status"] == "skipped" and "production" in r["reason"] for r in out["drill_results"])


@pytest.mark.parametrize("body,ok", [
    ({"mode": "scheduled", "schedule_interval_hours": 6}, True),
    ({"targets": ["gaia-core-candidate"]}, True),
    ({"targets": ["gaia-core"]}, False),
    ({"targets": "gaia-core-candidate"}, False),
    ({"drill_types": ["container", "rm -rf"]}, False),
    ({"mode": "chaos"}, False),
    ({"shell": "x"}, False),
    ({"schedule_interval_hours": 0}, False),
])
def test_config_allowlist(body, ok):
    assert (main.config_problem(body) is None) is ok


def test_meditation_enter_refuses_production(shared):
    from fastapi.testclient import TestClient
    c = TestClient(main.app)
    assert c.post("/meditation/enter", json={"targets": ["gaia-core"]}).status_code == 400
    assert c.post("/config", json={"targets": ["gaia-web"]}).status_code == 400
    r = c.post("/meditation/enter", json={"targets": ["gaia-mcp-candidate"]})
    assert r.status_code == 200 and r.json()["meditation"]["targets"] == ["gaia-mcp-candidate"]
