"""Her face (tl1p.3): the sketch she chose to be seen as, for Studio to draw live.

She chooses it with sketch(face); gaia-mcp writes /shared/face/face.json. Until
she has, this says so and Studio draws a placeholder marked as one.
"""

import json
import os
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(tags=["face"])

FACE_FILE = Path(os.environ.get("GAIA_FACE_FILE", "/shared/face/face.json"))


@router.get("/api/face")
async def get_face():
    try:
        face = json.loads(FACE_FILE.read_text())
    except FileNotFoundError:
        return JSONResponse({"placeholder": True, "spec": None,
                             "detail": "she hasn't chosen a face yet"}, status_code=404)
    except (OSError, ValueError):
        return JSONResponse({"placeholder": True, "spec": None, "detail": "her face file is unreadable"},
                            status_code=503)
    if not isinstance(face, dict) or not isinstance(face.get("spec"), dict):
        return JSONResponse({"placeholder": True, "spec": None, "detail": "her face file has no spec"},
                            status_code=503)
    return {"placeholder": False, "spec": face["spec"], "sketch_id": face.get("sketch_id"),
            "title": face.get("title", ""), "set_at": face.get("set_at")}
