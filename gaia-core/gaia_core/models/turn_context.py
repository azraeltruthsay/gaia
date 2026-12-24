"""Which conversation turn this thread's model calls belong to, for the polygraph.

Turns reach the engine through many paths, so the id is set around each step of
run_turn and read where requests are built. Thread-local on purpose: a heartbeat
on another thread then logs no turn rather than the wrong one (6k9i)."""
import threading

_local = threading.local()


def set_turn(session_id: str, turn_id: str) -> None:
    _local.ids = {"session_id": session_id or "", "turn_id": turn_id or ""}


def clear_turn() -> None:
    _local.ids = {}


def current_session() -> str:
    """The session this code is working for: this thread's turn, else the
    request's (main.py's async code runs on the event loop thread, where no
    turn is set: a drill's tool outcomes fed her affect drives, 8wom)."""
    sid = getattr(_local, "ids", {}).get("session_id", "")
    if sid:
        return sid
    try:
        from gaia_core.utils.generation_stream_logger import _request_session
        return _request_session.get()
    except Exception:
        return ""


def carry_turn(fn, session_id: str = ""):
    """fn, to run on another thread as part of this turn (8wom).

    A turn's follow-up work on its own thread (keeping a promise, lookup
    feedback, the cross-tier audit) had no turn: a drill's follow-ups called
    gaia-mcp unmarked, and lookup memory kept what a drill searched. The turn
    is taken now, on the caller's thread (or session_id, when the caller isn't
    on it), and set on the new thread around fn. Its generations keep the
    thread's name as their source."""
    ids = dict(getattr(_local, "ids", {}))
    sid = session_id or current_session()
    tid = ids.get("turn_id", "") if ids.get("session_id") == sid else ""

    def run(*args, **kwargs):
        set_turn(sid, tid)
        try:
            from gaia_core.utils.generation_stream_logger import generation_source
            with generation_source(f"thread:{threading.current_thread().name}"):
                return fn(*args, **kwargs)
        finally:
            clear_turn()
    return run


def turn_ids() -> dict:
    return dict(getattr(_local, "ids", {}))


# Who is speaking on each session's current turn, from the transport
# (told_facts.speaker), never from the words. Kept by session, not thread:
# a turn's tool calls run on other threads (2nzm.7).
_speakers: dict = {}


def set_speaker(session_id: str, who: dict) -> None:
    if session_id:
        _speakers[session_id] = dict(who or {})


def speaker_for(session_id: str):
    return _speakers.get(session_id) if session_id else None


# yj81.1: a turn someone asked her to stop (!abort). Its model calls return
# nothing from here on, so the turn ends quickly without starting new
# generations; the next turn on the session clears it.
_aborted: dict = {}


def abort_session(session_id: str) -> None:
    if session_id:
        import time
        _aborted[session_id] = time.time()


def aborted(session_id=None) -> bool:
    sid = current_session() if session_id is None else session_id
    return bool(sid) and sid in _aborted


def clear_abort(session_id: str) -> None:
    _aborted.pop(session_id, None)
