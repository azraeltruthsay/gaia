"""Protected files are matched by repo path and never self-deploy."""

from gaia_common.utils.codemind_engine import is_vital_organ
from gaia_common.utils.codemind_manifest import restart_requests_dir
from gaia_common.utils.protected_paths import is_protected, repo_relative


def test_repo_relative_strips_candidates_and_absolute_prefixes():
    assert repo_relative("/repo/candidates/gaia-mcp/gaia_mcp/server.py") == "gaia-mcp/gaia_mcp/server.py"
    assert repo_relative("candidates/gaia-common/gaia_common/utils/totp.py") == \
        "gaia-common/gaia_common/utils/totp.py"
    assert repo_relative("/gaia/GAIA_Project/gaia-core/gaia_core/x.py") == "gaia-core/gaia_core/x.py"
    assert repo_relative("helpers.py") is None


def test_security_and_loop_files_are_protected_in_either_tree():
    for p in ("candidates/gaia-common/gaia_common/utils/service_auth.py",
              "/repo/candidates/gaia-common/gaia_common/utils/domain_tools.py",
              "gaia-common/gaia_common/utils/outbound_privacy.py",
              "candidates/gaia-common/gaia_common/utils/codemind_manifest.py",
              "candidates/gaia-core/gaia_core/utils/cli_auth.py",
              "candidates/gaia-core/gaia_core/cognition/told_facts.py",
              "candidates/gaia-core/gaia_core/cognition/sleep_task_scheduler.py",
              "candidates/gaia-mcp/gaia_mcp/approval.py",
              "candidates/gaia-mcp/gaia_mcp/server.py",
              "candidates/gaia-doctor/doctor.py",
              "candidates/gaia-orchestrator/gaia_orchestrator/main.py",
              "candidates/gaia-common/gaia_common/utils/flag_defaults.py",
              "docker-compose.candidate.yml",
              "candidates/gaia-core/Dockerfile.candidate"):
        assert is_protected(p), p


def test_ordinary_files_are_not_protected():
    for p in ("candidates/gaia-core/gaia_core/cognition/routing_rules.py",
              "candidates/gaia-web/gaia_web/server.py",          # not gaia_mcp/server.py
              "candidates/gaia-common/gaia_common/utils/recency.py",
              ""):
        assert not is_protected(p), p


def test_vital_organ_includes_protected_paths():
    assert is_vital_organ("/repo/candidates/gaia-common/gaia_common/utils/service_auth.py")
    assert is_vital_organ("main.py")
    assert not is_vital_organ("/repo/candidates/gaia-core/gaia_core/cognition/routing_rules.py")


def test_restart_requests_dir_is_off_shared_by_default(monkeypatch):
    monkeypatch.delenv("GAIA_DEPLOY_REQUESTS_DIR", raising=False)
    assert restart_requests_dir() == "/deploy_requests/restart_requests"
    monkeypatch.setenv("GAIA_DEPLOY_REQUESTS_DIR", "/elsewhere")
    assert restart_requests_dir() == "/elsewhere"
