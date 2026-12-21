"""The blueprint gate (o8py): problems a change brings into the blueprints
block it; problems that were already there, and env differences, don't."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blueprint_gate as bg  # noqa: E402

FINDINGS = """# Inventory findings

## Calls to routes that don't exist ({n})

{calls}

## Env: candidate differs from production

{env}

## Writable mounts of the whole repo

None.
"""
REFS = "# References that lead nowhere\n\n## x\n\n{refs}\n"
TIERS = "| tier | tools |\n"


def _findings(calls=(), env=()):
    return FINDINGS.format(n=len(calls), calls="\n".join(f"- {c}" for c in calls) or "None.",
                           env="\n".join(f"- {e}" for e in env) or "None.")


def _refs(refs=()):
    return REFS.format(refs="\n".join(f"- {d}: `{r}`" for d, r in refs) or "None.")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    out = tmp_path / "knowledge" / "blueprints" / "generated"
    out.mkdir(parents=True)
    (tmp_path / "knowledge" / "blueprints" / "AUTHORITY_TIERS.md").write_text(TIERS)
    pages = {}
    monkeypatch.setattr(bg.gi, "compose_config", lambda *a, **k: {})
    monkeypatch.setattr(bg.gi, "build", lambda prod, cand: {})
    monkeypatch.setattr(bg.gi, "render", lambda inv: dict(pages))
    monkeypatch.setattr(bg, "render_tiers", lambda root: TIERS)

    def state(before, after):
        for n, t in before.items():
            (out / n).write_text(t)
        pages.clear()
        pages.update(after)
        return tmp_path
    return state


def test_a_new_missing_route_blocks_and_nothing_is_written(repo):
    root = repo({"FINDINGS.md": _findings(), "REFERENCES.md": _refs()},
                {"FINDINGS.md": _findings(["gaia-core -> gaia-mcp `/gone` (main.py:10)"]), "REFERENCES.md": _refs()})
    r = bg.gate(root, write=True)
    assert not r["ok"] and r["blocked"] == ["Calls to routes that don't exist: gaia-core -> gaia-mcp `/gone`"]
    assert not r["written"] and "gone" not in (root / "knowledge/blueprints/generated/FINDINGS.md").read_text()


def test_an_old_problem_that_moved_lines_does_not_block(repo):
    root = repo({"FINDINGS.md": _findings(["a -> b `/x` (m.py:10)"]), "REFERENCES.md": _refs([("d.md", "old.py")])},
                {"FINDINGS.md": _findings(["a -> b `/x` (m.py:42)"]), "REFERENCES.md": _refs([("d.md", "old.py")]),
                 "gaia-core.md": "# gaia-core\n"})
    r = bg.gate(root, write=True)
    assert r["ok"] and r["existing"]["Calls to routes that don't exist"] == 1
    assert r["written"] and (root / "knowledge/blueprints/generated/gaia-core.md").exists()


def test_a_newly_broken_reference_blocks(repo):
    root = repo({"FINDINGS.md": _findings(), "REFERENCES.md": _refs()},
                {"FINDINGS.md": _findings(), "REFERENCES.md": _refs([("knowledge/blueprints/X.md", "gaia_core/y.py")])})
    r = bg.gate(root)
    assert r["blocked"] == ["References that lead nowhere: knowledge/blueprints/X.md: gaia_core/y.py"]


def test_new_env_differences_are_reported_not_blocking(repo):
    root = repo({"FINDINGS.md": _findings(), "REFERENCES.md": _refs()},
                {"FINDINGS.md": _findings(env=["gaia-doctor `X`: prod `None`, candidate `0`"]),
                 "REFERENCES.md": _refs()})
    r = bg.gate(root)
    assert r["ok"] and r["new_other"] == ["Env: candidate differs from production: gaia-doctor `X`: prod `None`, candidate `0`"]


def test_stale_authority_tiers_block(repo, monkeypatch):
    root = repo({"FINDINGS.md": _findings(), "REFERENCES.md": _refs()},
                {"FINDINGS.md": _findings(), "REFERENCES.md": _refs()})
    monkeypatch.setattr(bg, "render_tiers", lambda root: "| tier | tools |\n| T3 | new |\n")
    r = bg.gate(root)
    assert not r["ok"] and "AUTHORITY_TIERS.md no longer matches" in r["blocked"][0]


def test_the_first_references_page_has_nothing_to_compare_with(repo):
    root = repo({"FINDINGS.md": _findings()},
                {"FINDINGS.md": _findings(), "REFERENCES.md": _refs([("d.md", "old.py")])})
    assert bg.gate(root)["ok"]
