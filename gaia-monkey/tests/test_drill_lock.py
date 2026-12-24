"""Simon Says and the Serenity run share one drill lock."""
import pytest
from fastapi.testclient import TestClient

from gaia_monkey import drill_lock, main


def test_one_holder_at_a_time(shared):
    h = drill_lock.acquire("serenity", "20261223-000000")
    assert drill_lock.holder()["kind"] == "serenity"
    with pytest.raises(drill_lock.Busy):
        drill_lock.acquire("simon")
    h.release()
    assert drill_lock.holder() is None
    with drill_lock.hold("simon"):
        assert drill_lock.holder()["kind"] == "simon"


def test_simon_waits_for_a_serenity_run(shared, monkeypatch):
    monkeypatch.setitem(main._simon_state, "running", False)
    h = drill_lock.acquire("serenity", "x")
    try:
        r = TestClient(main.app).post("/simon/run", json={})
        assert r.status_code == 409 and "already going" in r.json()["detail"]
    finally:
        h.release()
