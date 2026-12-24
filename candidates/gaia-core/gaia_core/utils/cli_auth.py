"""Is this gaia CLI message really from the operator? (GAIA_Project-k4vi)

Authority comes from the channel, never from the words. The gaia command signs
each message with a key only the operator's user can read on the host
(~/.gaia/secrets/gaia_cli_key); here the same key is a Docker secret mounted in
gaia-core alone. A message whose signature checks is the operator's; any other
CLI message is from someone.

The signature covers the time, the session and the message, so it can't be
moved to another message or session; it is good for WINDOW seconds and only
once. The key itself never travels.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from typing import Dict, Optional

KEY_PATH = os.environ.get("GAIA_CLI_KEY_PATH", "/run/secrets/gaia_cli_key")
WINDOW = 300          # seconds a signature is good for, either side of now
_SEEN: Dict[str, float] = {}
# Signatures already used, kept on disk too so a restart (or a second process
# sharing the file) doesn't accept one again within its window.
SEEN_PATH = os.environ.get("GAIA_CLI_SEEN_PATH") or os.path.join(
    os.environ.get("SHARED_DIR", "/shared"), "cli_auth", "seen.json")
_TURN: Dict[str, bool] = {}   # session -> whether its latest CLI turn was signed
_LOCK = threading.Lock()


def note_turn(session_id: str, verified: bool) -> None:
    """Remember whether this session's current CLI turn checked (main.py sets
    it each turn), so code later in the turn can ask (campaign_scope)."""
    if not session_id:
        return
    with _LOCK:
        _TURN.pop(session_id, None)
        _TURN[session_id] = verified is True
        while len(_TURN) > 500:
            del _TURN[next(iter(_TURN))]


def turn_verified(session_id: str) -> bool:
    """Whether this session's current turn came signed from the operator's CLI."""
    with _LOCK:
        return _TURN.get(session_id or "") is True


def message(ts: int, session_id: str, prompt: str) -> bytes:
    """What is signed. The gaia CLI builds the same bytes (gaia_cli/chat.py)."""
    return f"gaia-cli/v1\n{int(ts)}\n{session_id}\n{prompt}".encode("utf-8")


def sign(key: bytes, ts: int, session_id: str, prompt: str) -> str:
    return hmac.new(key, message(ts, session_id, prompt), hashlib.sha256).hexdigest()


def _key() -> Optional[bytes]:
    try:
        with open(KEY_PATH, "rb") as fh:
            key = fh.read().strip()
    except OSError:
        return None
    return key if len(key) >= 32 else None


def verify(auth, session_id: str, prompt: str, now: Optional[float] = None,
           key: Optional[bytes] = None) -> bool:
    """Whether `auth` ({"ts": ..., "sig": ...}) signs this message with the key."""
    if not isinstance(auth, dict):
        return False
    key = key if key is not None else _key()
    if not key:
        return False
    try:
        ts = int(auth.get("ts"))
        sig = str(auth.get("sig") or "")
    except (TypeError, ValueError):
        return False
    now = time.time() if now is None else now
    if abs(now - ts) > WINDOW or len(sig) != 64:
        return False
    if not hmac.compare_digest(sig, sign(key, ts, session_id or "", prompt or "")):
        return False
    with _LOCK:   # once only: a copied request can't be sent again
        _SEEN.update(_load_seen())
        for s, t in list(_SEEN.items()):
            if now - t > 2 * WINDOW:
                del _SEEN[s]
        if sig in _SEEN:
            return False
        _SEEN[sig] = now
        _save_seen(_SEEN)
    return True


def _load_seen() -> Dict[str, float]:
    try:
        with open(SEEN_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _save_seen(seen: Dict[str, float]) -> None:
    try:
        os.makedirs(os.path.dirname(SEEN_PATH) or ".", exist_ok=True)
        tmp = f"{SEEN_PATH}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(seen, fh)
        os.replace(tmp, SEEN_PATH)
    except OSError:
        pass   # the in-memory record still holds for this process
