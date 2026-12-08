"""gjuh.10: save_samvega_artifact marks prose findings noted and counts repeats."""
import json

from gaia_core.cognition import samvega as S


def _art(text, trigger="confidence_mismatch"):
    return S.SamvegaArtifact(timestamp="2026-12-08T20:00:00+00:00", session_id="s", trigger=trigger,
                             what_went_wrong=text, weight=0.4)


def test_prose_finding_noted_then_repeat_counted(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMVEGA_DIR", str(tmp_path))
    monkeypatch.setattr(S, "SAMVEGA_DIR", tmp_path)
    p1 = S.save_samvega_artifact(_art("The response failed to align."))
    d = json.loads(p1.read_text())
    assert d["status"] == "noted" and d["count"] == 1 and d["signature"].startswith("confidence_mismatch|")
    p2 = S.save_samvega_artifact(_art("The response failed to align!"))
    assert p2 == p1 and len(list(tmp_path.glob("samvega_*.json"))) == 1
    assert json.loads(p1.read_text())["count"] == 2


def test_cross_tier_audit_left_to_its_own_stamp(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMVEGA_DIR", str(tmp_path))
    monkeypatch.setattr(S, "SAMVEGA_DIR", tmp_path)
    p = S.save_samvega_artifact(_art("x", trigger="cross_tier_audit"))
    assert "status" not in json.loads(p.read_text())
