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


def is_drill_session(session_id) -> bool:
    return bool(session_id) and str(session_id).startswith(DRILL_PREFIXES)


def would_have(method: str, params: dict) -> dict:
    """What a drill's write returns: it passed every check and was not done."""
    shown = {k: v for k, v in (params or {}).items() if not str(k).startswith("_")}
    return {"ok": True, "drill": True, "done": False,
            "result": f"(drill) {method} passed its checks and was not carried out",
            "would": {"method": method, "params": shown}}
