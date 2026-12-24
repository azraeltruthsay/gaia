"""hktt.4: the code drill mutates a throwaway copy, never the source or a container."""
import io
import tarfile
from types import SimpleNamespace

import pytest

from gaia_monkey import chaos_engine as ce, fault_injector


@pytest.fixture
def svc(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    s = root / "candidates" / "gaia-core-candidate-src"
    (s / "pkg").mkdir(parents=True)
    (s / "tests").mkdir()
    (s / "pkg" / "__init__.py").write_text("")
    (s / "pkg" / "adder.py").write_text("import os\n\n\ndef add(a, b):\n    total = a + b\n    return total\n" + "#" * 120)
    (s / "tests" / "test_adder.py").write_text("from pkg.adder import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    (s / "tests" / "test_other.py").write_text("def test_x():\n    assert True\n")
    (s / "data").mkdir()
    (s / "data" / "big.bin").write_bytes(b"x" * 10)
    common = root / "candidates" / "gaia-common"
    common.mkdir(parents=True)
    (common / "lib.py").write_text("X = 1\n")
    monkeypatch.setattr(ce, "GAIA_PROJECT_ROOT", root)
    monkeypatch.setitem(fault_injector.SERVICE_CODE_DIRS, "gaia-core-candidate", s)
    monkeypatch.setattr(fault_injector, "pick_target_file", lambda name: s / "pkg" / "adder.py")
    return s


def _names(payload):
    with tarfile.open(fileobj=io.BytesIO(payload)) as t:
        return {m.name: t.extractfile(m).read().decode() for m in t.getmembers()}


def test_copy_carries_the_fault_and_skips_data(svc):
    target = svc / "pkg" / "adder.py"
    files = _names(ce.build_copy(svc, svc.parent / "gaia-common", target, "BROKEN"))
    assert files["svc/pkg/adder.py"] == "BROKEN" and "gc/lib.py" in files
    assert not any(n.startswith("svc/data") for n in files)
    assert "BROKEN" not in target.read_text()


def test_tests_for_finds_importers(svc):
    assert ce.tests_for(svc, svc / "pkg" / "adder.py") == ["tests/test_adder.py"]


def _drill(svc, monkeypatch, codes):
    calls, inputs = [], []
    seq = iter(codes)

    def run(cmd, **k):
        calls.append(cmd)
        if cmd[:2] == ["docker", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="localhost:5000/gaia-core-candidate:local\n", stderr="")
        inputs.append(k.get("input"))
        return SimpleNamespace(returncode=next(seq), stdout=b"1 failed", stderr=b"")

    monkeypatch.setattr(ce.subprocess, "run", run)
    monkeypatch.setattr(ce, "check_health", lambda *a: (_ for _ in ()).throw(AssertionError("no health checks")))
    before = (svc / "pkg" / "adder.py").read_text()
    out = ce.run_code_drill(["gaia-core-candidate"], difficulty=2)
    assert (svc / "pkg" / "adder.py").read_text() == before        # source untouched
    return out["drill_results"][0], calls, inputs


def test_a_caught_fault(svc, monkeypatch):
    r, calls, inputs = _drill(svc, monkeypatch, [0, 1])
    assert r["status"] == "caught"
    runs = [c for c in calls if c[:2] == ["docker", "run"]]
    assert len(runs) == 2
    for c in runs:
        assert "--rm" in c and c[c.index("--network") + 1] == "none"
        assert "-v" not in c and "--volume" not in c and "--mount" not in c
        assert not any(x in c for x in ("exec", "restart", "stop"))
    assert _names(inputs[0])["svc/pkg/adder.py"] == (svc / "pkg" / "adder.py").read_text()   # baseline unmutated
    assert _names(inputs[1])["svc/pkg/adder.py"] != (svc / "pkg" / "adder.py").read_text()


def test_a_missed_fault(svc, monkeypatch):
    r, _, _ = _drill(svc, monkeypatch, [0, 0])
    assert r["status"] == "missed"


def test_a_broken_baseline_says_nothing(svc, monkeypatch):
    r, calls, _ = _drill(svc, monkeypatch, [1])
    assert r["status"] == "error" and "without the fault" in r["reason"]


def test_no_production_target(svc, monkeypatch):
    monkeypatch.setattr(ce.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    out = ce.run_code_drill(["gaia-core"], difficulty=1)
    assert out["drill_results"][0]["status"] == "skipped"
