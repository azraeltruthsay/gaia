"""The doctor gates self-deploy manifests before acting: files must belong to
the listed services, protected files go to the architect queue, manifests are
read only from the deploy drop-box, the rollback anchor comes from the
orchestrator, and chaos notifications only touch candidates."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doctor  # noqa: E402


def _manifest(**kw):
    m = {"manifest_version": 1, "id": "m1", "requested_by": "codemind", "services": ["core"],
         "tier": "source", "change_summary": "fix", "status": "pending",
         "promote_files": ["candidates/gaia-core/gaia_core/cognition/routing_rules.py"]}
    m.update(kw)
    return m


def test_protected_paths():
    assert doctor.is_protected_path("candidates/gaia-common/gaia_common/utils/service_auth.py")
    assert doctor.is_protected_path("candidates/gaia-mcp/gaia_mcp/server.py")
    assert doctor.is_protected_path("candidates/gaia-doctor/doctor.py")
    assert doctor.is_protected_path("docker-compose.yml")
    assert doctor.is_protected_path("candidates/gaia-common/gaia_common/utils/codemind_engine.py")
    assert not doctor.is_protected_path("candidates/gaia-core/gaia_core/cognition/routing_rules.py")
    assert not doctor.is_protected_path("candidates/gaia-web/gaia_web/server.py")


def test_list_matches_codemind_copy():
    here = Path(__file__).resolve()
    for root in [here.parents[2] / "gaia-common", Path("/gaia-common"), Path("/gc")]:
        f = root / "gaia_common" / "utils" / "protected_paths.py"
        if f.exists():
            ns: dict = {}
            exec(compile(f.read_text(), str(f), "exec"), ns)
            assert tuple(ns["PROTECTED_REPO_PATHS"]) == doctor.PROTECTED_REPO_PATHS
            assert tuple(ns["PROTECTED_NAMES"]) == doctor.PROTECTED_NAMES
            return
    pytest.skip("gaia-common's protected_paths.py is not mounted here")


def test_files_must_belong_to_listed_services():
    reason, _ = doctor.manifest_file_problems(_manifest(
        services=["common"], promote_files=["candidates/gaia-mcp/gaia_mcp/server.py"]))
    assert reason
    reason, _ = doctor.manifest_file_problems(_manifest(
        services=["core"], promote_files=["candidates/gaia-mcp/gaia_mcp/approval.py"]))
    assert reason and "listed services" in reason
    reason, _ = doctor.manifest_file_problems(_manifest(
        services=["common"], promote_files=["candidates/gaia-common/gaia_common/utils/recency.py"]))
    assert reason and "library" in reason
    reason, _ = doctor.manifest_file_problems(_manifest(
        promote_files=["candidates/gaia-core/../gaia-mcp/gaia_mcp/x.py"]))
    assert reason
    reason, prot = doctor.manifest_file_problems(_manifest())
    assert reason is None and prot == []
    reason, prot = doctor.manifest_file_problems(_manifest(
        services=["common", "core"],
        promote_files=["candidates/gaia-common/gaia_common/utils/service_auth.py"]))
    assert reason is None and prot == ["candidates/gaia-common/gaia_common/utils/service_auth.py"]


@pytest.fixture
def dropbox(tmp_path, monkeypatch):
    req = tmp_path / "deploy" / "restart_requests"
    req.mkdir(parents=True)
    legacy = tmp_path / "shared" / "doctor" / "restart_requests"
    legacy.mkdir(parents=True)
    queue = tmp_path / "shared" / "doctor" / "architect_queue"
    monkeypatch.setattr(doctor, "RESTART_REQUESTS_DIR", req)
    monkeypatch.setattr(doctor, "LEGACY_RESTART_REQUESTS_DIR", legacy)
    monkeypatch.setattr(doctor, "ARCHITECT_QUEUE_DIR", queue)
    monkeypatch.setattr(doctor, "SELF_DEPLOY_ENABLED", True)
    monkeypatch.setattr(doctor, "record_drift_alert", lambda *a: None)
    monkeypatch.setattr(doctor, "is_maintenance_active", lambda: False)
    monkeypatch.setattr(doctor, "_orch_json", lambda path, payload=None, timeout=30: {"state": "sleep"})
    started = []
    monkeypatch.setattr(doctor.threading, "Thread",
                        lambda target, args=(), daemon=None: type("T", (), {"start": lambda self: started.append(args)})())
    monkeypatch.setattr(doctor, "_self_deploy_running", False)
    return req, legacy, queue, started


def test_protected_manifest_goes_to_architect_queue(dropbox):
    req, _, queue, started = dropbox
    (req / "m1.json").write_text(json.dumps(_manifest(
        services=["mcp"], promote_files=["candidates/gaia-mcp/gaia_mcp/approval.py"])))
    doctor.process_restart_manifests()
    assert not started
    [staged] = list(queue.glob("*.json"))
    m = json.loads(staged.read_text())
    assert m["status"] == "awaiting_architect" and m["protected_files"]


def test_stray_files_are_rejected(dropbox):
    req, _, queue, started = dropbox
    (req / "m1.json").write_text(json.dumps(_manifest(
        services=["common"], promote_files=["candidates/gaia-mcp/gaia_mcp/tools_extra.py"])))
    doctor.process_restart_manifests()
    assert not started
    [archived] = list((req / "archive").glob("*.json"))
    assert json.loads(archived.read_text())["status"] == "rejected"


def test_ordinary_manifest_proceeds(dropbox):
    req, _, _, started = dropbox
    (req / "m1.json").write_text(json.dumps(_manifest()))
    doctor.process_restart_manifests()
    assert len(started) == 1


def test_manifest_on_shared_is_not_read(dropbox):
    req, legacy, _, started = dropbox
    (legacy / "m1.json").write_text(json.dumps(_manifest()))
    doctor.process_restart_manifests()
    assert not started
    assert (legacy / "m1.json").exists()


def test_drop_box_default_is_off_shared():
    import os
    assert "GAIA_DEPLOY_REQUESTS_DIR" in os.environ or \
        str(doctor.RESTART_REQUESTS_DIR) == "/deploy_requests/restart_requests"


def test_promote_sends_services_and_rollback_uses_orchestrator_lkg(tmp_path, monkeypatch):
    calls = []

    def orch(path, payload=None, timeout=30):
        calls.append((path, payload))
        if path == "/candidate/snapshot":
            return {"sha": "a" * 40}
        if path == "/deploy/promote":
            return {"ok": True, "promoted": payload["files"]}
        if path == "/deploy/lkg":
            return {"sha": "b" * 40}
        return {"ok": True}

    monkeypatch.setattr(doctor, "_orch_json", orch)
    monkeypatch.setattr(doctor, "_blueprint_gate", lambda: (True, "", {}))
    monkeypatch.setattr(doctor, "_deadman_verify", lambda c, s: (False, "health timeout", None))
    monkeypatch.setattr(doctor, "_source_digest", lambda s: "d")
    monkeypatch.setattr(doctor, "record_drift_alert", lambda *a: None)
    monkeypatch.setattr(doctor, "RESTART_REQUESTS_DIR", tmp_path)
    monkeypatch.setattr(doctor.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": ""})())
    path = tmp_path / "m1.json"
    m = _manifest()
    path.write_text(json.dumps(m))
    doctor._execute_self_deploy(path, m)
    promote = next(p for c, p in calls if c == "/deploy/promote")
    assert promote["services"] == ["core"]
    rollback = next(p for c, p in calls if c == "/deploy/rollback")
    assert rollback["sha"] == "b" * 40


def test_chaos_notification_only_for_candidates():
    ok = doctor.chaos_target_problem("gaia-core-candidate", "candidates/gaia-core/tests/test_x.py")
    assert ok is None
    assert doctor.chaos_target_problem("gaia-core", "gaia-core/gaia_core/main.py")
    assert doctor.chaos_target_problem("elasticsearch", "candidates/gaia-mcp/gaia_mcp/approval.py")
    assert doctor.chaos_target_problem("gaia-core-candidate", "candidates/gaia-mcp/gaia_mcp/approval.py")
    assert doctor.chaos_target_problem("gaia-core-candidate", "candidates/gaia-core/../../etc/passwd")
    assert doctor.chaos_target_problem("gaia-core-candidate", "/etc/passwd")


def test_chaos_handler_ignores_other_services(monkeypatch):
    called = []
    monkeypatch.setattr(doctor, "repair_candidate_file", lambda *a, **k: called.append(a) or {})
    monkeypatch.setattr(doctor.time, "sleep", lambda s: None)
    doctor._handle_chaos_notification({"service": "gaia-orchestrator",
                                       "file": "gaia-orchestrator/gaia_orchestrator/main.py"})
    assert called == []
