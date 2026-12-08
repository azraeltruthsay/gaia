"""gjuh.9: the palace's system wing renders the digest; no digest, no change."""
import json

from gaia_common.utils import palace_library as P

DIGEST = {
    "generated_at": "2026-12-08T19:00:00+00:00", "window_days": 7,
    "signatures": [
        {"service": "gaia-core", "level": "ERROR", "logger": "GAIA.VLLMRemote", "signature": "vLLM HTTP error #",
         "last24": 11, "total": 43, "trend": "steady", "last_seen": "2026-12-08T18:00:00+00:00"},
        {"service": "gaia-mcp", "level": "WARNING", "logger": "GAIA.MCPServer", "signature": "Approval denied",
         "last24": 0, "total": 9, "trend": "stopped", "last_seen": "2026-12-05T18:00:00+00:00"},
    ],
    "gear_shifts": [{"at": "2026-12-08T06:04:04+00:00", "from_state": "parked", "to_state": "awake",
                     "trigger": "wake_signal", "reason": "gpu_wake", "error": None}],
    "doctor": {"active": ["past_claims"], "recent": [], "maintenance_mode": False},
    "issues": [{"id": "gi-1", "title": "jsonrpc 500", "still_seen": False, "last24": 0, "last_seen": None}],
}


def test_rooms_render(tmp_path, monkeypatch):
    p = tmp_path / "digest.json"
    p.write_text(json.dumps(DIGEST))
    monkeypatch.setenv("SYSTEM_DIGEST_PATH", str(p))
    errors = P.GENERATORS["system_digest"](room="errors")
    assert set(errors) == {"_index.md", "gaia-core.md", "gaia-mcp.md"}
    assert "vLLM HTTP error # (11 in the last day, 43 in all; steady" in errors["gaia-core.md"]
    assert "gaia-mcp.md: 1 kinds, 0 still happening" in errors["_index.md"]
    gears = P.GENERATORS["system_digest"](room="gears")["shifts.md"]
    assert "parked -> awake (trigger wake_signal, reason gpu_wake)" in gears and "PST" in gears
    health = P.GENERATORS["system_digest"](room="health")["health.md"]
    assert "- past_claims" in health and "gi-1 jsonrpc 500: not seen in the window" in health


def test_no_digest_leaves_the_shelf(tmp_path, monkeypatch):
    monkeypatch.setenv("SYSTEM_DIGEST_PATH", str(tmp_path / "none.json"))
    assert P.GENERATORS["system_digest"](room="errors") is None
