"""
Conversation management routes for multi-conversation chat.

Proxies CRUD operations and context pool actions to gaia-core's
session management endpoints.
"""

import logging
import os

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("GAIA.Web.Conversations")

router = APIRouter()

CORE_URL = os.getenv("CORE_ENDPOINT", "http://gaia-core:6415")


@router.get("/")
async def list_conversations():
    """List all conversations with metadata."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{CORE_URL}/api/sessions")
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse(
                status_code=resp.status_code,
                content={"error": f"Core returned {resp.status_code}"},
            )
    except httpx.ConnectError:
        logger.warning("Cannot reach gaia-core for session list")
        return JSONResponse(status_code=502, content={"error": "gaia-core unreachable"})
    except Exception as e:
        logger.error("list_conversations failed: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@router.post("/")
async def create_conversation(request: Request):
    """Create a new conversation session."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{CORE_URL}/api/sessions",
                json=body,
                headers={"Content-Type": "application/json"},
            )
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse(
                status_code=resp.status_code,
                content={"error": f"Core returned {resp.status_code}"},
            )
    except httpx.ConnectError:
        logger.warning("Cannot reach gaia-core to create session")
        return JSONResponse(status_code=502, content={"error": "gaia-core unreachable"})
    except Exception as e:
        logger.error("create_conversation failed: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@router.delete("/{session_id}")
async def delete_conversation(session_id: str):
    """Archive and delete a conversation."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.delete(f"{CORE_URL}/api/sessions/{session_id}")
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse(
                status_code=resp.status_code,
                content={"error": f"Core returned {resp.status_code}"},
            )
    except httpx.ConnectError:
        logger.warning("Cannot reach gaia-core to delete session %s", session_id)
        return JSONResponse(status_code=502, content={"error": "gaia-core unreachable"})
    except Exception as e:
        logger.error("delete_conversation failed: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@router.put("/{session_id}/title")
async def rename_conversation(session_id: str, request: Request):
    """Rename a conversation."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.put(
                f"{CORE_URL}/api/sessions/{session_id}/meta",
                json=body,
                headers={"Content-Type": "application/json"},
            )
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse(
                status_code=resp.status_code,
                content={"error": f"Core returned {resp.status_code}"},
            )
    except httpx.ConnectError:
        logger.warning("Cannot reach gaia-core to rename session %s", session_id)
        return JSONResponse(status_code=502, content={"error": "gaia-core unreachable"})
    except Exception as e:
        logger.error("rename_conversation failed: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@router.get("/{session_id}/history")
async def get_history(session_id: str):
    """Get full message history for context joining."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{CORE_URL}/api/sessions/{session_id}/history")
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse(
                status_code=resp.status_code,
                content={"error": f"Core returned {resp.status_code}"},
            )
    except httpx.ConnectError:
        logger.warning("Cannot reach gaia-core for session %s history", session_id)
        return JSONResponse(status_code=502, content={"error": "gaia-core unreachable"})
    except Exception as e:
        logger.error("get_history failed: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@router.post("/{session_id}/push")
async def push_message(session_id: str, request: Request):
    """Deliver a message into a live session, routed by the session_id's
    existing transport prefix (``discord_dm_<user_id>``, ``discord_<channel_id>``,
    ``web_<hash>``). Used by gaia-core's cross-tier audit (e8hf Phase B) to
    surface a same-conversation self-correction instead of only a silent
    next-sleep-cycle samvega fold. Best-effort for the caller: always
    returns 200 with a ``delivered`` flag rather than raising, since the
    caller is a fire-and-forget background thread with nothing to retry on.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})

    text = (body or {}).get("text", "").strip()
    source = (body or {}).get("source", "autonomous")
    if not text:
        return JSONResponse(status_code=400, content={"error": "Missing 'text'"})

    try:
        if session_id.startswith("discord_dm_"):
            from gaia_web.discord_interface import send_to_user
            user_id = session_id[len("discord_dm_"):]
            ok = await send_to_user(user_id, text)
            return {"delivered": ok, "channel": "discord_dm"}

        if session_id.startswith("discord_"):
            from gaia_web.discord_interface import send_to_channel
            # Channel sessions are discord_channel_<id>; "channel_<id>" isn't a channel id.
            channel_id = session_id[len("discord_"):]
            channel_id = channel_id.removeprefix("channel_")
            pages = [p for p in ((body or {}).get("pages") or []) if isinstance(p, dict)]
            ok = await send_to_channel(channel_id, text, reply_to_message_id=(body or {}).get("reply_to"),
                                       pages=pages or None)
            return {"delivered": ok, "channel": "discord_channel"}

        if session_id.startswith("web_"):
            from gaia_web.routes.autonomous import append_autonomous_message
            ok = append_autonomous_message(text, source, session_id)
            return {"delivered": ok, "channel": "web"}

        logger.info("push_message: unrecognized session_id prefix %s", session_id)
        return {"delivered": False, "channel": "none"}
    except Exception as e:
        logger.error("push_message failed for %s: %s", session_id, e)
        return JSONResponse(status_code=200, content={"delivered": False, "error": str(e)})


@router.post("/{session_id}/retract")
async def retract_message(session_id: str, request: Request):
    """Delete her own latest message in a Discord channel session (optionally
    the latest containing a given text). Her history is kept by gaia-core."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not session_id.startswith("discord_channel_"):
        return JSONResponse(status_code=400, content={"error": "only Discord channel sessions"})
    from gaia_web.discord_interface import retract_own_message
    text = await retract_own_message(session_id[len("discord_channel_"):], (body or {}).get("containing", ""))
    return {"retracted": text is not None, "text": text}


@router.post("/{session_id}/edit")
async def edit_message(session_id: str, request: Request):
    """Edit her own latest message containing `containing` to `text`. Her
    history is updated by gaia-core (revise.py).

    - Discord channel or DM: edited on Discord; returns the text it replaced.
    - Web chat (aidw.10): the messages live in the browser, so an ``edit``
      event goes out on the autonomous stream and the page swaps the text in
      that conversation. gaia-web can't see the old text; gaia-core has it.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    containing, text = (body or {}).get("containing", ""), (body or {}).get("text", "")
    if not containing.strip() or not text.strip():
        return JSONResponse(status_code=400, content={"error": "need 'containing' and 'text'"})
    if session_id.startswith("discord_channel_"):
        from gaia_web.discord_interface import edit_own_message
        old = await edit_own_message(session_id[len("discord_channel_"):], containing, text)
        return {"edited": old is not None, "old": old}
    if session_id.startswith("discord_dm_"):
        from gaia_web.discord_interface import edit_own_message
        old = await edit_own_message("", containing, text, user_id=session_id[len("discord_dm_"):])
        return {"edited": old is not None, "old": old}
    if session_id.startswith("web_"):
        from gaia_web.routes.autonomous import append_edit_event
        ok = append_edit_event(session_id, containing, text)
        return {"edited": ok, "old": None}
    return JSONResponse(status_code=400, content={"error": "unknown session type"})


@router.post("/{session_id}/pool-summary")
async def generate_pool_summary(session_id: str):
    """Generate a context pool summary for this conversation."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{CORE_URL}/api/sessions/{session_id}/summary")
            if resp.status_code == 200:
                return resp.json()
            return JSONResponse(
                status_code=resp.status_code,
                content={"error": f"Core returned {resp.status_code}"},
            )
    except httpx.ConnectError:
        logger.warning("Cannot reach gaia-core for session %s summary", session_id)
        return JSONResponse(status_code=502, content={"error": "gaia-core unreachable"})
    except Exception as e:
        logger.error("generate_pool_summary failed: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})
