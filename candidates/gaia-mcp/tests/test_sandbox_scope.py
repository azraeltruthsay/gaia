"""Shell path checks, interpreter refusal, read/list scope, the write-path
check for replace, the Production Lock allowlist and the Kanka key source."""

import logging
from pathlib import Path

import pytest

from gaia_mcp import tools
from gaia_mcp.approval import ApprovalStore


def _shield():
    return ApprovalStore(ttl_seconds=10)


def _shell(cmd, cwd=None):
    store = _shield()
    store._validate_shell_command(cmd.lower())
    store._validate_shell_paths(cmd, cwd=cwd)


# ── shell: paths are checked as the program receives them ────────────────

@pytest.mark.parametrize("cmd", [
    "grep -r . /run",
    "grep -rh WORD /",
    "find /run -name test",
    "find / -name pinned.json",
    "ls /",
    "du /proc",
    'grep -c WORD /pr"oc"/1/environ',
    'cat "/pr"oc/self/environ',
    "cat /run/secre'ts'/example",
    "grep -r x /auth",
    "ls /auth/notebooklm",
    "ls /authority",
    "grep -r x /sys",
    "grep --file=/run/secrets/example word",
    "grep -f/run/secrets/example word",
    "cat /etc/hostname",
])
def test_shell_refuses_protected_paths(cmd):
    with pytest.raises(ValueError):
        _shell(cmd, cwd="/app")


def test_shell_resolves_relative_paths_against_cwd():
    with pytest.raises(ValueError):
        _shell("cat ../../proc/1/environ", cwd="/app/sub")
    with pytest.raises(ValueError):
        _shell("grep -r x ..", cwd="/run/x")


def test_shell_walkers_check_the_working_directory():
    with pytest.raises(ValueError):
        _shell("grep -r word", cwd="/")
    with pytest.raises(ValueError):
        _shell("find", cwd="/run")


def test_shell_follows_symlinks(tmp_path):
    link = tmp_path / "elsewhere"
    link.symlink_to("/run")
    with pytest.raises(ValueError):
        _shell(f"grep -r x {link}", cwd="/app")


def test_shell_unparseable_command_is_refused():
    with pytest.raises(ValueError):
        _shell('grep "unterminated /knowledge', cwd="/app")


@pytest.mark.parametrize("cmd", [
    "grep -r TODO /knowledge",
    "ls /sandbox",
    "ls",
    "echo hello world",
    "find /knowledge -name notes.md",
    "date",
    "du -sh /sandbox",
    "grep -n word /gaia/GAIA_Project/candidates/gaia-mcp/gaia_mcp/tools.py",
])
def test_shell_allows_ordinary_commands(cmd):
    _shell(cmd, cwd="/app")


@pytest.mark.parametrize("cmd", [
    'python -Sc "print(1)"',
    "python -cprint(42)",
    "python /sandbox/notes.py",
    "python -m platform",
    "python3 -Ic pass",
    "perl -e 1",
    "bash script.sh",
])
def test_shell_refuses_interpreters_with_arguments(cmd):
    with pytest.raises(ValueError):
        _shield()._validate_shell_command(cmd.lower())


def test_python_not_in_safe_execute_functions():
    import json
    import gaia_common
    constants = Path(gaia_common.__file__).parent / "constants" / "gaia_constants.json"
    safe = set(json.loads(constants.read_text())["SAFE_EXECUTE_FUNCTIONS"])
    assert safe, "the constants file should list shell commands"
    assert not {"python", "python3"} & safe


def test_full_shield_on_run_shell():
    with pytest.raises(ValueError):
        _shield().validate_against_blast_shield("run_shell", {"command": "grep -r . /run"})
    _shield().validate_against_blast_shield("run_shell", {"command": "echo hi"})


# ── replace: the shield reads file_path; the write-path check applies ────

def test_shield_reads_replace_file_path():
    with pytest.raises(ValueError):
        _shield().validate_against_blast_shield(
            "replace", {"file_path": "/etc/hosts", "old_string": "a", "new_string": "b"})


@pytest.fixture
def scratch_roots(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "candidates" / "gaia-core").mkdir(parents=True)
    (repo / "gaia-study").mkdir()
    (repo / "scripts").mkdir()
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(tools, "_REPO", str(repo))
    monkeypatch.setattr(tools, "_write_roots", lambda: [data.resolve(), repo.resolve()])
    return repo, data, tmp_path


def test_replace_refuses_paths_outside_the_write_roots(scratch_roots):
    _, _, base = scratch_roots
    outside = base / "outside.txt"
    outside.write_text("alpha")
    with pytest.raises(ValueError):
        tools._replace_impl({"file_path": str(outside), "old_string": "alpha", "new_string": "beta"})
    assert outside.read_text() == "alpha"


def test_replace_inside_write_roots(scratch_roots):
    _, data, _ = scratch_roots
    f = data / "note.md"
    f.write_text("alpha")
    tools._replace_impl({"file_path": str(f), "old_string": "alpha", "new_string": "beta"})
    assert f.read_text() == "beta"


def test_replace_refuses_secret_shaped_names(scratch_roots):
    _, data, _ = scratch_roots
    f = data / ".env"
    f.write_text("A=1")
    with pytest.raises(ValueError):
        tools._replace_impl({"file_path": str(f), "old_string": "1", "new_string": "2"})


def test_preflight_checks_replace_path(scratch_roots):
    _, _, base = scratch_roots
    msg = tools.preflight("replace", {"file_path": str(base / "x.txt"), "old_string": "a", "new_string": "b"})
    assert msg and "not allowed" in msg.lower()


# ── Production Lock: only candidates/ in the repo, no env override ───────

@pytest.mark.parametrize("rel", ["gaia-study/x.py", "scripts/promote.sh", "docker-compose.yml", "gaia-core/x.py"])
def test_production_lock_is_an_allowlist(scratch_roots, monkeypatch, rel):
    repo, _, _ = scratch_roots
    monkeypatch.setenv("BREAKGLASS_EMERGENCY", "1")
    with pytest.raises(PermissionError):
        tools._checked_write_path(str(repo / rel))


def test_production_lock_allows_candidates(scratch_roots):
    repo, _, _ = scratch_roots
    target = repo / "candidates" / "gaia-core" / "x.py"
    assert tools._checked_write_path(str(target)) == target.resolve()


# ── list_dir: same roots as the other listing tools ──────────────────────

def test_list_dir_refuses_outside_roots():
    with pytest.raises(ValueError, match="not allowed"):
        tools._list_dir_impl({"path": "/run"})


def test_list_dir_hides_secret_names(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_LIST_ROOTS", (str(tmp_path),))
    for name in ("notes.md", ".env", "service_api_key.txt", "server.pem"):
        (tmp_path / name).write_text("x")
    assert tools._list_dir_impl({"path": str(tmp_path)})["entries"] == ["notes.md"]


# ── read_file scope ──────────────────────────────────────────────────────

@pytest.mark.parametrize("path,refused", [
    ("/gaia/GAIA_Project/.git/config", True),
    ("/gaia/GAIA_Project/gaia-core/logs/chat_history/notes.md", True),
    ("/gaia/GAIA_Project/gaia-core/shared/sessions.json", True),
    ("/gaia/GAIA_Project/gaia-core/data/shared/session_vectors/archive/a.json", True),
    ("/knowledge/5c/raw_sessions/a.jsonl", True),
    ("/knowledge/5c/notes.md", True),
    ("/gaia/GAIA_Project/candidates/gaia-core/discord_dm_123.md", True),
    ("/knowledge/app.log", True),
    ("/knowledge/conf/service_token.json", True),
    ("/gaia/GAIA_Project/candidates/gaia-core/gaia_core/utils/token_budget.py", False),
    ("/gaia/GAIA_Project/candidates/gaia-mcp/gaia_mcp/tools.py", False),
    ("/knowledge/curricula/lesson.md", False),
])
def test_read_scope_refusal(path, refused):
    assert bool(tools._read_scope_refusal(Path(path))) is refused


@pytest.fixture
def scoped_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_LIST_ROOTS", (str(tmp_path),))
    f = tmp_path / "logs" / "service.txt"
    f.parent.mkdir()
    f.write_text("line")
    return f


def test_read_file_scope_log_mode_reads_and_logs(scoped_file, monkeypatch, caplog):
    monkeypatch.delenv("READ_FILE_SCOPE_MODE", raising=False)
    with caplog.at_level(logging.WARNING):
        out = tools._read_file_impl({"path": str(scoped_file)})
    assert out["content"] == "line"
    assert any(r.getMessage().startswith("harden-log: read_file would refuse") for r in caplog.records)


def test_read_file_scope_enforce_refuses(scoped_file, monkeypatch):
    monkeypatch.setenv("READ_FILE_SCOPE_MODE", "enforce")
    with pytest.raises(ValueError, match="isn't readable"):
        tools._read_file_impl({"path": str(scoped_file)})


def test_read_file_scope_enforce_reads_ordinary_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_LIST_ROOTS", (str(tmp_path),))
    monkeypatch.setenv("READ_FILE_SCOPE_MODE", "enforce")
    f = tmp_path / "notes.md"
    f.write_text("hello")
    assert tools._read_file_impl({"path": str(f)})["content"] == "hello"


def test_read_file_scope_mode_reader(monkeypatch):
    from gaia_common.utils.flag_defaults import read_file_scope_mode
    monkeypatch.delenv("READ_FILE_SCOPE_MODE", raising=False)
    assert read_file_scope_mode() == "log"
    monkeypatch.setenv("READ_FILE_SCOPE_MODE", "Enforce")
    assert read_file_scope_mode() == "enforce"
    monkeypatch.setenv("READ_FILE_SCOPE_MODE", "something")
    assert read_file_scope_mode() == "log"


# ── Kanka key: secret file first, env as fallback ────────────────────────

def test_kanka_key_from_secret_file(tmp_path, monkeypatch):
    from gaia_mcp.kanka_tools import resolve_kanka_api_key
    secret = tmp_path / "kanka_api_key"
    secret.write_text("file-key\n")
    monkeypatch.setenv("KANKA_SECRET_FILE", str(secret))
    monkeypatch.setenv("KANKA_API_KEY", "env-key")
    assert resolve_kanka_api_key() == "file-key"


def test_kanka_key_env_fallback(tmp_path, monkeypatch):
    from gaia_mcp.kanka_tools import resolve_kanka_api_key
    monkeypatch.setenv("KANKA_SECRET_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv("KANKA_API_KEY", "env-key")
    assert resolve_kanka_api_key() == "env-key"
    monkeypatch.delenv("KANKA_API_KEY")
    assert resolve_kanka_api_key() == ""


@pytest.mark.parametrize("cmd", [
    "find /knowledge -fprint /knowledge/x.txt",
    "find /shared -fprint0 /shared/x",
    "find /shared -fprintf /shared/x %p",
    "find /knowledge -fls /knowledge/x",
    "find /shared -ok true ;",
    "find /shared -okdir true ;",
])
def test_find_that_runs_or_writes_is_refused(cmd):
    with pytest.raises(ValueError):
        _shield()._validate_shell_command(cmd)


def test_plain_find_still_runs():
    _shield()._validate_shell_command("find /knowledge -name notes.md")


@pytest.mark.parametrize("path", [
    "/knowledge/system_reference/core_identity.json",
    "/knowledge/primer/gaia_primer.md",
    "/shared/journals/cognition/2026/12/x.md",
    "/knowledge/mempalace/conversations/discord_dm_1.jsonl",
])
def test_her_continuity_isnt_written_by_her_tools(path):
    # 9yd2.1: whatever is approved
    with pytest.raises(ValueError):
        _shield().validate_against_blast_shield("write_file", {"path": path, "content": "x"})


def test_her_other_notes_stay_writable():
    _shield().validate_against_blast_shield("write_file", {"path": "/knowledge/notes/today.md", "content": "x"})
