"""Her pictures (tl1p.2): she writes a spec in her visual language; it's drawn and kept.

Every picture is saved with the spec as she wrote it and as it was used, so she
can see what she made, look again later, and revise from her own last version.
Only /shared/sketches and her face file (/shared/face) are written.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

SKETCH_DIR = Path(os.environ.get("GAIA_SKETCH_DIR", "/shared/sketches"))
# Her face (tl1p.3): the sketch she chose to be seen as. gaia-web serves it to Studio.
FACE_FILE = Path(os.environ.get("GAIA_FACE_FILE", "/shared/face/face.json"))
_ID = re.compile(r"^[0-9]{8}T[0-9]{6}_[0-9a-f]{6}$")


def _spec_from(p: dict) -> dict:
    spec = p.get("spec")
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError as e:
            raise ValueError(f"spec isn't JSON: {e}") from None
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object (her visual language: field, particles, palette, ...)")
    return spec


def sketch_draw(p: dict) -> dict:
    """Render her spec; return where the picture is, the spec as used, and notes."""
    from gaia_common.utils.visual_language import render
    try:
        spec = _spec_from(p)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    t0 = time.time()
    img, used, notes = render(spec)
    SKETCH_DIR.mkdir(parents=True, exist_ok=True)
    sid = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + os.urandom(3).hex()
    path = SKETCH_DIR / f"{sid}.png"
    img.save(path)
    record = {"id": sid, "title": str(p.get("title") or "")[:120], "spec": spec, "used": used,
              "notes": notes, "revises": str(p.get("revises") or "") or None,
              "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 2)}
    (SKETCH_DIR / f"{sid}.json").write_text(json.dumps(record, indent=1))
    return {"ok": True, "id": sid, "image": str(path), "size": used["size"], "notes": notes,
            "seconds": record["seconds"]}


def sketch_list(p: dict) -> dict:
    try:
        limit = max(1, min(int(p.get("limit") or 10), 50))
    except (TypeError, ValueError):
        limit = 10
    if not SKETCH_DIR.exists():
        return {"ok": True, "sketches": []}
    out = []
    for f in sorted(SKETCH_DIR.glob("*.json"), reverse=True)[:limit]:
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        out.append({"id": r["id"], "title": r.get("title", ""), "made_at": r.get("made_at"),
                    "revises": r.get("revises"), "image": str(SKETCH_DIR / f"{r['id']}.png")})
    return {"ok": True, "sketches": out}


def sketch_show(p: dict) -> dict:
    sid = str(p.get("id") or "").strip()
    if not _ID.match(sid):
        return {"ok": False, "error": "unknown sketch id (sketch list shows them)"}
    f = SKETCH_DIR / f"{sid}.json"
    if not f.exists():
        return {"ok": False, "error": f"no sketch {sid}"}
    r = json.loads(f.read_text())
    return {"ok": True, **r, "image": str(SKETCH_DIR / f"{sid}.png")}


def sketch_face(p: dict, chooser: str = "") -> dict:
    """Make one of her sketches her face: Studio draws its spec, moved by her state.

    With no id, says which sketch her face is now. ``chooser`` is the caller's
    speaker kind: her own work and Azrael choose; anyone else is told so.
    """
    sid = str(p.get("id") or "").strip()
    current = None
    if FACE_FILE.exists():
        try:
            current = json.loads(FACE_FILE.read_text())
        except ValueError:
            current = None
    if not sid:
        if not current:
            return {"ok": True, "face": None, "text": "I haven't chosen a face yet: a placeholder stands in."}
        return {"ok": True, "face": {k: current.get(k) for k in ("sketch_id", "title", "set_at")}}
    if chooser not in ("operator", "background"):
        return {"ok": True, "changed": False,
                "text": "My face is mine to choose, on my own or with Azrael, so I won't change it here. "
                        "I'm glad to draw you something, though."}
    if not _ID.match(sid):
        return {"ok": False, "error": "unknown sketch id (sketch list shows them)"}
    f = SKETCH_DIR / f"{sid}.json"
    if not f.exists():
        return {"ok": False, "error": f"no sketch {sid}"}
    r = json.loads(f.read_text())
    face = {"sketch_id": sid, "title": r.get("title", ""), "spec": r.get("spec"),
            "set_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "previous": (current or {}).get("sketch_id")}
    FACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FACE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(face, indent=1))
    tmp.replace(FACE_FILE)
    return {"ok": True, "changed": True, "face": {k: face[k] for k in ("sketch_id", "title", "set_at", "previous")}}
