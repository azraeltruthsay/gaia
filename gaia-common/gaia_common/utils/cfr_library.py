"""Her library in CFR: her founding documents and blueprints, ingested so her
CFR tools find them (nr5h.1.1, Azrael 2026-12-20: she should reason from her
documents first, and look them up with her CFR tooling).

Each document gets a readable id: founding.<name> for
knowledge/system_reference/core_documents, blueprint.<name> for
knowledge/blueprints, blueprint.generated.<name> for the pages generated from
the code. A document is ingested again only when its text changed (its sha256
is kept with it), and one whose file is gone is forgotten. Ingesting has a
mind summarise each section, so a sync with changes needs one loaded.

    python -m gaia_common.utils.cfr_library [--knowledge /knowledge] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger("GAIA.CFR.Library")

PREFIXES = ("founding.", "blueprint.")


def library_files(knowledge: Path) -> dict:
    """doc id -> path of every document in her library."""
    out = {}
    for path in sorted((knowledge / "system_reference" / "core_documents").glob("*.md")):
        out[f"founding.{path.stem}"] = path
    blueprints = knowledge / "blueprints"
    for path in sorted([*blueprints.glob("*.md"), *blueprints.glob("*.json")]):
        out[f"blueprint.{path.stem}"] = path
    for path in sorted((blueprints / "generated").glob("*.md")):
        out[f"blueprint.generated.{path.stem}"] = path
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(manager, knowledge: Path, dry_run: bool = False) -> dict:
    """Bring CFR's copy of her library up to date: {"added", "updated",
    "unchanged", "forgotten", "failed"}, lists of doc ids."""
    files = library_files(knowledge)
    report: dict = {"added": [], "updated": [], "unchanged": [], "forgotten": [], "failed": []}
    index = manager.status().get("documents", {})
    for doc_id in sorted(index):
        if doc_id.startswith(PREFIXES) and doc_id not in files:
            report["forgotten"].append(doc_id)
            if not dry_run:
                manager.forget(doc_id)
    for doc_id, path in files.items():
        sha = _sha(path)
        tree = manager._load_tree(doc_id)
        if tree is not None and tree.metadata.get("source_sha256") == sha and \
                all(s.state != "raw" for s in tree.sections):
            report["unchanged"].append(doc_id)
            continue
        report["updated" if tree is not None else "added"].append(doc_id)
        if dry_run:
            continue
        if tree is not None and tree.metadata.get("source_sha256") != sha:
            manager.forget(doc_id)               # its text changed: read it fresh
        result = manager.ingest(str(path), doc_id=doc_id)
        if not result.get("ok"):
            report["failed"].append(doc_id)
            logger.warning("CFR library: %s not ingested: %s", doc_id, result.get("error"))
            continue
        tree = manager._load_tree(doc_id)
        tree.metadata["source_sha256"] = sha
        manager._save_tree(tree)
    return report


def main(argv=None) -> int:
    from gaia_common.utils.cfr_manager import CFRManager
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--knowledge", default="/knowledge")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    report = sync(CFRManager(), Path(a.knowledge), a.dry_run)
    print(json.dumps({k: (v if k != "unchanged" else len(v)) for k, v in report.items()}, indent=1))
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
