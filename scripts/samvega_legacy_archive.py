#!/usr/bin/env python3
"""Move Samvega findings from before the ledger into samvega/archive (gjuh.10).

The 1,577 "legacy" findings (no status; written by auditors in their own prose,
never checked against a source, 77% one trigger) sit with the live ledger and
feed readers that take "the most recent N" (the curriculum builder). Archived,
they stay countable: samvega(list, status=patterns) groups across the archive.

Dry run by default. Moves only; --restore moves them back (manifest).
Run in gaia-core:  docker exec gaia-core python /gaia/... --apply
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

from gaia_common.utils import samvega_ledger as L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    root = L.samvega_dir()
    arch = root / "archive"
    manifest = arch / "legacy_manifest.jsonl"
    if a.restore:
        n = 0
        for line in manifest.read_text().splitlines():
            name = json.loads(line)["file"]
            if (arch / name).exists() and not (root / name).exists():
                os.replace(arch / name, root / name)
                n += 1
        print(f"restored {n}")
        return 0
    legacy = []
    for p in sorted(root.glob("samvega_*.json")):
        d = L._load(p)
        if d is not None and not d.get("status"):
            legacy.append((p, d))
    by = collections.Counter((d.get("trigger") or "?", (d.get("timestamp") or "")[:7]) for _, d in legacy)
    groups = collections.Counter(L.signature(d) for _, d in legacy)
    print(f"{len(legacy)} legacy findings, {len(groups)} distinct; by trigger/month:")
    for k, v in sorted(by.items(), key=lambda x: x[0][1]):
        print(f"  {k[1]} {k[0]}: {v}")
    if not a.apply:
        print("dry run; --apply to move them to", arch)
        return 0
    arch.mkdir(exist_ok=True)
    with open(manifest, "a", encoding="utf-8") as fh:
        for p, _ in legacy:
            os.replace(p, arch / p.name)
            fh.write(json.dumps({"file": p.name}) + "\n")
    print(f"moved {len(legacy)} to {arch}; manifest {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
