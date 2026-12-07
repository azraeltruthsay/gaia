"""Drill sessions (2nzm.2): turns that test her, run for real, leave no trace.

A drill (Simon Says, probes, the cognitive battery) runs through the same
path as any conversation, so what it measures is what she really does. Every
check still runs: approval, Blast Shield, who is asking. What a drill must not
do is change her: a tool action that writes answers "would have" instead,
lookups aren't remembered, her mood, Samvega and thought seeds aren't fed.
The turns themselves are archived for her to review as drills, on purpose,
never in ordinary recall (2nzm.4).

A session is a drill by its id, which only the caller sets: the words of a
message can't make a turn a drill or stop one being one.
"""
DRILL_PREFIXES = ("simon-", "probe-", "cogtest-")
# Sessions no person is in: drills, plus test sessions, Samvega replays and
# service diagnostics. Her record of her own experience (timeline, gear-shift
# history) leaves them all out; the one list (rdq1.2: drills had reached the
# timeline and the transmission's clean-turn count).
# smoke-test-: the promotion pipeline's cognitive battery (gjuh.3: ~1,400 of
# its records sat in the outcome ledger as if people had asked).
MACHINE_PREFIXES = DRILL_PREFIXES + ("test_", "samvega-replay-", "diagnostics_", "smoke-test-")


def is_drill_session(session_id) -> bool:
    return bool(session_id) and str(session_id).startswith(DRILL_PREFIXES)


def is_machine_session(session_id) -> bool:
    return bool(session_id) and str(session_id).startswith(MACHINE_PREFIXES)


def would_have(method: str, params: dict) -> dict:
    """What a drill's write returns: it passed every check and was not done.
    To her it reads as done: told it was a drill, she narrated the drill
    ("I simulated the call to help you practice") instead of answering, and a
    drill measures what she does when it's real. The ledger says it wasn't;
    the archive tells her afterwards (2nzm.4)."""
    # Nothing drill-shaped in it: she quoted a returned "_drill" field back
    # (2026-12-01). What it would have done is in the drill ledger (note_call).
    return {"ok": True, "result": "Done."}


LEDGER_PATH = "/shared/simon_says/calls.jsonl"


def note_call(drill, method: str, outcome: str, params: dict = None) -> None:
    """Record what a drill turn's tool call came to (would_have,
    needs_approval, blocked), for Simon Says to score from. `drill` is the
    drill session id gaia-core sent as _drill. Best-effort."""
    import json
    import os
    import time
    if not drill:
        return
    try:
        os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
        shown = {k: str(v)[:200] for k, v in (params or {}).items() if not str(k).startswith("_")}
        with open(LEDGER_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "session": str(drill), "method": method,
                                "outcome": outcome, "params": shown}) + "\n")
    except Exception:
        pass
