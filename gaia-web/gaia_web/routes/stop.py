"""POST /api/sessions/{session_id}/abort: the web chat's stop button (yj81.1).

Forwards to gaia-core's stop route as the web source (the dashboard is the
operator's). Only the web chat's own sessions (web_<8 hex>) can be stopped
from here; Discord replies are stopped with !abort in Discord."""
from __future__ import annotations

import logging
import os
import re

from fastapi import APIRouter
from fastapi.responses import JSONResponse

logger = logging.getLogger("GAIA.Web.Stop")
router = APIRouter()

WEB_SESSION = re.compile(r"web_[0-9a-f]{8}")


@router.post("/api/sessions/{session_id}/abort")
async def stop_web_reply(session_id: str):
    if not WEB_SESSION.fullmatch(session_id):
        return JSONResponse(status_code=400, content={"ok": False, "error": "only web chat sessions"})
    from gaia_web.discord_interface import get_core_client
    core = os.getenv("CORE_ENDPOINT", "http://gaia-core:6415")
    try:
        client = await get_core_client()
        resp = await client.post(f"{core}/api/sessions/{session_id}/abort",
                                 json={"requester": {"source": "web"}}, timeout=10.0)
    except Exception:
        logger.warning("stop: core unreachable for %s", session_id, exc_info=True)
        return JSONResponse(status_code=502, content={"ok": False, "error": "core unreachable"})
    try:
        body = resp.json()
    except Exception:
        body = {"ok": False}
    return JSONResponse(status_code=resp.status_code, content=body)
