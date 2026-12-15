"""The code watcher deploys on a change of content, not of mtime (rdq1.8), and
not on a change to a test (dotq).
A change to shared code a service mounts is a change to the service (2026-11-27)."""
import inspect
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doctor  # noqa: E402


def _service(tmp_path, monkeypatch):
    core, common = tmp_path / "gaia-core", tmp_path / "gaia-common"
    core.mkdir()
    common.mkdir()
    (core / "a.py").write_text("x = 1\n")
    (common / "b.py").write_text("y = 1\n")
    monkeypatch.setitem(doctor.SERVICE_CODE_DIRS, "gaia-core", core)
    monkeypatch.setitem(doctor.SERVICE_SHARED_DIRS, "gaia-core", [common])
    return core, common


def test_a_gaia_common_edit_counts_for_the_services_that_mount_it(tmp_path, monkeypatch):
    core, common = _service(tmp_path, monkeypatch)
    before = doctor._service_fingerprint("gaia-core")
    (common / "b.py").write_text("y = 2\n")
    assert doctor._service_fingerprint("gaia-core") != before


def test_a_touch_is_not_a_change(tmp_path, monkeypatch):
    core, _ = _service(tmp_path, monkeypatch)
    before = doctor._service_fingerprint("gaia-core")
    later = time.time() + 100
    os.utime(core / "a.py", (later, later))
    (core / "a.py").write_text("x = 1\n")   # same content, new mtime
    assert doctor._service_fingerprint("gaia-core") == before


def test_an_older_copy_and_a_deletion_are_changes(tmp_path, monkeypatch):
    core, _ = _service(tmp_path, monkeypatch)
    before = doctor._service_fingerprint("gaia-core")
    (core / "a.py").write_text("x = 0\n")
    old = time.time() - 10_000
    os.utime(core / "a.py", (old, old))   # copied in with an older mtime
    after_copy = doctor._service_fingerprint("gaia-core")
    assert after_copy != before
    (core / "a.py").unlink()
    assert doctor._service_fingerprint("gaia-core") != after_copy


def test_a_test_file_is_not_a_change_but_a_module_is(tmp_path, monkeypatch):
    core, common = _service(tmp_path, monkeypatch)
    before = doctor._service_fingerprint("gaia-core")
    for rel in ("tests/test_new.py", "tests/helpers.py", "gaia_core/cognition/tests/test_x.py",
                "conftest.py", "e2e_smoke_test.py", "test_scratch.py"):
        (core / rel).parent.mkdir(parents=True, exist_ok=True)
        (core / rel).write_text("assert True\n")
    (common / "tests").mkdir()
    (common / "tests" / "test_shared.py").write_text("assert True\n")
    assert doctor._service_fingerprint("gaia-core") == before    # dotq
    (core / "gaia_core").mkdir(exist_ok=True)
    (core / "gaia_core" / "testing_tools.py").write_text("z = 1\n")   # a module, not a test
    assert doctor._service_fingerprint("gaia-core") != before


def test_the_doctor_never_fixes_lint():
    src = inspect.getsource(doctor)
    assert '"--fix"' not in src and "'--fix'" not in src
    assert not hasattr(doctor, "_attempt_lint_autofix")
