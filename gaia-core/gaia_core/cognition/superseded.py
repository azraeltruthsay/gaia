"""A reply overtaken by the person's next message (2027-01-02).

Her turns run one at a time (main._turn_semaphore). A person who writes
again while she is still answering wrote without seeing her reply; sent as
it is, it lands under their newer message and answers the conversation as
it was ("Where do you want to pick up?" right after "It was really just
dropping some ideas out for fun"). So when her reply is about to go out and
the same person's next message is already waiting behind this turn, the
draft is set aside: not sent, and taken out of her history. The waiting
message becomes hers to answer, with both of the person's messages in front
of her, so one reply covers both.

Discord only: on the web the reply streams as it is written, so there is
nothing to hold back. A message answered late (catch_up) never overtakes.
Off with SUPERSEDE_OVERTAKEN_REPLY=0.
"""
from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from typing import Dict, List, Optional

logger = logging.getLogger("GAIA.Superseded")

_lock = threading.Lock()
_ids = itertools.count(1)
_waiting: Dict[str, List[dict]] = {}   # session_id -> turns not yet started
_takes_over: set = set()                # entry ids that answer an overtaken reply


def enabled() -> bool:
    return os.environ.get("SUPERSEDE_OVERTAKEN_REPLY", "1").strip() != "0"


def who(packet_data: dict) -> dict:
    """session, source, user and catch_up of a packet (as the transport set them)."""
    header = (packet_data or {}).get("header") or {}
    routing = header.get("output_routing") or {}
    primary = routing.get("primary") or {}
    source = routing.get("source_destination") or ""
    return {"session_id": header.get("session_id") or "",
            "source": str(getattr(source, "value", source)).lower(),
            "user_id": str(primary.get("user_id") or ""),
            "catch_up": bool((primary.get("metadata") or {}).get("catch_up"))}


def _eligible(w: dict) -> bool:
    return enabled() and w["source"] == "discord" and bool(w["session_id"]) and bool(w["user_id"])


def arrive(packet_data: dict) -> Optional[int]:
    """A turn arrived and may wait for the one in flight. Returns its entry id."""
    w = who(packet_data)
    if not _eligible(w) or w["catch_up"]:
        return None
    eid = next(_ids)
    with _lock:
        _waiting.setdefault(w["session_id"], []).append(
            {"id": eid, "user_id": w["user_id"], "at": time.time()})
    return eid


def start(entry_id: Optional[int], session_id: str) -> bool:
    """The turn starts (or ends without starting). True if it answers a
    reply of hers that it overtook."""
    if entry_id is None:
        return False
    with _lock:
        rest = [e for e in _waiting.get(session_id, []) if e["id"] != entry_id]
        if rest:
            _waiting[session_id] = rest
        else:
            _waiting.pop(session_id, None)
        if entry_id in _takes_over:
            _takes_over.discard(entry_id)
            return True
    return False


def overtaken(packet_data: dict, since: float) -> bool:
    """Her reply in this turn is about to go out: has the same person written
    again (arrived after this turn began) and is it waiting? If so, that turn
    takes this one over."""
    w = who(packet_data)
    if not _eligible(w):
        return False
    with _lock:
        for e in _waiting.get(w["session_id"], []):
            if e["user_id"] == w["user_id"] and e["at"] >= since:
                _takes_over.add(e["id"])
                return True
    return False


def set_aside(session_manager, session_id: str, start_index: int) -> int:
    """Take the replies she wrote in this turn out of her history (they were
    never sent). The person's message stays. Returns how many went."""
    try:
        history = session_manager.get_history(session_id)
    except Exception:
        logger.debug("set_aside: no history for %s", session_id, exc_info=True)
        return 0
    start_index = max(0, min(start_index, len(history)))
    keep = [m for m in history[start_index:] if m.get("role") != "assistant"]
    gone = len(history) - start_index - len(keep)
    if gone:
        history[start_index:] = keep
        try:
            session_manager._save_state()
        except Exception:
            logger.debug("set_aside: save failed for %s", session_id, exc_info=True)
    return gone


class Gate:
    """The turn's stream, chunk by chunk (NDJSON lines). At her first flush,
    if the same person has written again, the draft is taken back (a retract
    event) and nothing more of this reply is sent; other events pass."""

    _HELD = ('"type": "token"', '"type": "flush"', '"type": "retract"')

    def __init__(self, packet_data: dict, since: float):
        self.packet_data, self.since = packet_data, since
        self.sent = False    # a flush or a picture went out: she has spoken
        self.aside = False

    def passes(self, chunk: str) -> List[str]:
        head = chunk[:40]
        if self.aside:
            return [] if any(h in head for h in self._HELD) else [chunk]
        if '"type": "flush"' in head and not self.sent:
            if overtaken(self.packet_data, self.since):
                self.aside = True
                logger.info("session=%s: reply overtaken by the person's next message; set aside",
                            who(self.packet_data)["session_id"])
                return ['{"type": "retract"}\n']
            self.sent = True
        elif '"type": "page"' in head:
            self.sent = True   # a picture goes with this reply: it isn't held back
        return [chunk]
