"""Self-deploy hands: promote copies only plain files inside their trees and
only for the services a manifest names; rollback goes back along HEAD's
history; the last-known-good commit is kept in the orchestrator's own state;
candidate tests run in a throwaway container."""
import asyncio
import os
import subprocess

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from gaia_orchestrator import main as M


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "candidates" / "gaia-mcp" / "gaia_mcp").mkdir(parents=True)
    (root / "gaia-mcp" / "gaia_mcp").mkdir(parents=True)
    (root / "candidates" / "gaia-core" / "gaia_core").mkdir(parents=True)
    (root / "gaia-core" / "gaia_core").mkdir(parents=True)
    monkeypatch.setattr(M, "_REPO_ROOT", root)
    return root


def _promote(files, services):
    return asyncio.run(M.deploy_promote(M.DeployPromoteRequest(files=files, services=services)))


def test_plain_file_is_promoted(repo):
    (repo / "candidates/gaia-mcp/gaia_mcp/x.py").write_text("A = 1\n")
    out = _promote(["candidates/gaia-mcp/gaia_mcp/x.py"], ["mcp"])
    assert out["ok"] and (repo / "gaia-mcp/gaia_mcp/x.py").read_text() == "A = 1\n"


def test_symlinked_candidate_is_refused(repo, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("not code")
    os.symlink(outside, repo / "candidates/gaia-mcp/gaia_mcp/link.py")
    with pytest.raises(HTTPException):
        _promote(["candidates/gaia-mcp/gaia_mcp/link.py"], ["mcp"])
    assert not (repo / "gaia-mcp/gaia_mcp/link.py").exists()


def test_symlinked_directory_is_refused(repo, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "y.py").write_text("B = 2\n")
    os.symlink(elsewhere, repo / "candidates/gaia-mcp/gaia_mcp/sub")
    with pytest.raises(HTTPException):
        _promote(["candidates/gaia-mcp/gaia_mcp/sub/y.py"], ["mcp"])


def test_symlinked_destination_is_refused(repo, tmp_path):
    (repo / "candidates/gaia-mcp/gaia_mcp/z.py").write_text("C = 3\n")
    target = tmp_path / "target.py"
    target.write_text("orig")
    os.symlink(target, repo / "gaia-mcp/gaia_mcp/z.py")
    with pytest.raises(HTTPException):
        _promote(["candidates/gaia-mcp/gaia_mcp/z.py"], ["mcp"])
    assert target.read_text() == "orig"


def test_files_must_belong_to_listed_services():
    with pytest.raises(ValidationError):
        M.DeployPromoteRequest(files=["candidates/gaia-mcp/gaia_mcp/server.py"], services=["core"])
    with pytest.raises(ValidationError):
        M.DeployPromoteRequest(files=["candidates/gaia-mcp/gaia_mcp/server.py"], services=["common"])
    with pytest.raises(ValidationError):
        M.DeployPromoteRequest(files=["candidates/gaia-common/gaia_common/x.py"], services=["common"])
    ok = M.DeployPromoteRequest(files=["candidates/gaia-common/gaia_common/x.py"], services=["common", "core"])
    assert ok.services == ["common", "core"]


def test_services_are_required():
    with pytest.raises(ValidationError):
        M.DeployPromoteRequest(files=["candidates/gaia-core/gaia_core/x.py"])


def _git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@x", *args], cwd=root,
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    root = tmp_path / "g"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "a.txt").write_text("1")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-q", "-m", "one")
    first = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "-b", "side")
    (root / "a.txt").write_text("side")
    _git(root, "commit", "-q", "-am", "side")
    side = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    (root / "a.txt").write_text("2")
    _git(root, "commit", "-q", "-am", "two")
    monkeypatch.setattr(M, "_REPO_ROOT", root)
    return root, first, side


def test_ancestry(git_repo):
    _, first, side = git_repo
    assert M._is_ancestor_of_head(first)
    assert not M._is_ancestor_of_head(side)


def test_rollback_to_a_side_branch_is_refused(git_repo, monkeypatch):
    _, _, side = git_repo
    monkeypatch.setattr(M, "_docker_manager", object())
    req = M.DeployRollbackRequest(sha=side, services=["core"], scope="production")
    with pytest.raises(HTTPException) as e:
        asyncio.run(M.deploy_rollback(req))
    assert e.value.status_code == 422


def test_lkg_lives_in_deploy_state_and_must_be_on_head(git_repo, tmp_path, monkeypatch):
    _, first, side = git_repo
    monkeypatch.setattr(M, "_DEPLOY_STATE_DIR", tmp_path / "state")
    assert asyncio.run(M.deploy_lkg()) == {"sha": None}
    M._write_lkg(first, "gaia-self-deploy(x): fix")
    assert asyncio.run(M.deploy_lkg()) == {"sha": first}
    M._write_lkg(side, "elsewhere")
    assert asyncio.run(M.deploy_lkg()) == {"sha": None}
    (tmp_path / "state" / "lkg.json").write_text('{"sha": "--output=/tmp/x"}')
    assert M._read_lkg() is None


def test_candidate_tests_run_in_a_throwaway_container(monkeypatch):
    monkeypatch.setattr(M, "_CANDIDATE_TEST_MODELS_HOST", "/host/models")
    cmd = M.candidate_test_command("/app", ["tests/test_x.py"], "gaia-candidate-test-abc")
    joined = " ".join(cmd)
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert "exec" not in cmd
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "/host/models:/models:ro" in cmd
    assert "/run/secrets" not in joined and "gaia-core-candidate " not in joined + " "
    assert all(v.endswith(":ro") for i, v in enumerate(cmd) if i and cmd[i - 1] == "-v")
    assert cmd[-1] == "tests/test_x.py"


def test_candidate_tests_without_models_host_mount_no_models(monkeypatch):
    monkeypatch.setattr(M, "_CANDIDATE_TEST_MODELS_HOST", "")
    cmd = M.candidate_test_command("/gaia-common", ["tests/test_y.py"], "n")
    assert not any(v.endswith(":/models:ro") for v in cmd)
