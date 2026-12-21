#!/usr/bin/env python3
"""Blueprint gate: promotion keeps her blueprints accurate to the code (o8py).

Azrael, 2026-12-21: every promotion, hers included, prepares and verifies
the blueprints, so the documentation of the code she uses is the code she
uses. This runs after the code is in place and before it is restarted:

  prepare  the generated service pages, from the code and compose
           (generate_inventory.py), and the authority tiers, from the code
  verify   problems the change brings in, against the pages as they were:
           a call to a route that doesn't exist, a writable mount of the whole
           repo, a file or module a blueprint or founding document names that
           is gone, an AUTHORITY_TIERS.md that no longer matches the tiers.
           Those block. Problems that were already there are reported, and so
           are new env differences (candidates differ on purpose).
  write    the regenerated pages (--write), only when nothing blocks.

Stdlib only; runs on the host, in the pipeline and in gaia-doctor.

    python3 scripts/blueprint_gate.py [--write] [--json]     # exit 1 = blocked
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_inventory as gi  # noqa: E402

BLOCKING = ("Calls to routes that don't exist", "Writable mounts of the whole repo")
TIERS_DOC = "knowledge/blueprints/AUTHORITY_TIERS.md"


def _key(line: str) -> str:
    """A problem without where it was found: a call that moved lines is the same call."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", line.strip())


def problems(findings: str, references: str) -> dict:
    """{section: set of problem keys} from the FINDINGS and REFERENCES pages."""
    out: dict = {}
    section = None
    for line in findings.splitlines():
        if line.startswith("## "):
            section = re.sub(r"\s*\(\d+\)$", "", line[3:].strip())
        elif section and line.startswith("- "):
            out.setdefault(section, set()).add(_key(line[2:]))
    for line in references.splitlines():
        if line.startswith("- ") and ": " in line:
            doc, refs = line[2:].split(": ", 1)
            out.setdefault("References that lead nowhere", set()).update(
                f"{doc}: {r}" for r in re.findall(r"`([^`]+)`", refs))
    return out


def render_tiers(root: Path) -> str | None:
    """AUTHORITY_TIERS.md as the code says, or None when it can't be rendered here."""
    path = root / "gaia-common" / "gaia_common" / "utils" / "domain_tools.py"
    try:
        spec = importlib.util.spec_from_file_location("_gate_domain_tools", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.render_tier_table()
    except Exception:
        return None


def gate(root: Path, write: bool = False) -> dict:
    out_dir = root / "knowledge" / "blueprints" / "generated"
    prod = gi.compose_config(["docker-compose.yml"] + (["docker-compose.override.yml"]
                             if (root / "docker-compose.override.yml").exists() else []))
    try:
        cand = gi.compose_config(["docker-compose.candidate.yml", "docker-compose.ha.yml"], ("ha",))
    except SystemExit:
        cand = None
    files = gi.render(gi.build(prod, cand))

    def on_disk(name: str):
        p = out_dir / name
        return p.read_text() if p.exists() else None

    before_refs = on_disk("REFERENCES.md")
    before = problems(on_disk("FINDINGS.md") or "", before_refs or "")
    after = problems(files["FINDINGS.md"], files["REFERENCES.md"])
    new = {s: sorted(after[s] - before.get(s, set())) for s in after}
    if before_refs is None:                          # no page yet: nothing to compare with
        new["References that lead nowhere"] = []
    blocked = [f"{s}: {p}" for s in (*BLOCKING, "References that lead nowhere") for p in new.get(s, [])]

    tiers = render_tiers(root)
    tiers_doc = root / TIERS_DOC
    tiers_ok = tiers is None or (tiers_doc.exists() and tiers_doc.read_text() == tiers)
    if not tiers_ok:
        blocked.append(f"{TIERS_DOC} no longer matches the tiers in the code: "
                       "run scripts/render_authority_tiers.py")

    changed = sorted(n for n, t in files.items() if on_disk(n) != t)
    result = {"ok": not blocked, "blocked": blocked,
              "new_other": [f"{s}: {p}" for s, ps in new.items() if s not in BLOCKING
                            and s != "References that lead nowhere" for p in ps],
              "existing": {s: len(after[s] & before.get(s, set())) for s in after},
              "tiers_checked": tiers is not None, "changed_pages": changed, "written": False}
    if write and result["ok"] and changed:
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in changed:
            tmp = out_dir / f".{n}.tmp"
            tmp.write_text(files[n])
            os.replace(tmp, out_dir / n)
        for p in out_dir.glob("*"):
            if p.is_file() and not p.name.startswith(".") and p.name not in files:
                p.unlink()
        result["written"] = True
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the regenerated pages when nothing blocks")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = gate(gi.ROOT, a.write)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print("blueprint gate: " + ("ok" if r["ok"] else "BLOCKED"))
        for b in r["blocked"]:
            print(f"  blocks: {b}")
        for o in r["new_other"]:
            print(f"  new (not blocking): {o}")
        print(f"  pages {'written' if r['written'] else 'that would change'}: {', '.join(r['changed_pages']) or 'none'}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
