"""Samvega review: while she sleeps, she works through her ledger of
mistakes (aidw.7, GROUNDED_SPEECH.md part C4).

For each active finding (open, amended, investigating), oldest first:

  1. Review — the judgement is hers. She is shown what she was asked, what
     she said, the call that checked it and what the source showed, and
     writes one block: LESSON (a one-off: she could have looked and didn't),
     ISSUE + SYMPTOM + CAUSE (it will keep happening until her code
     changes), or DISMISS (the finding is wrong). Code files an ISSUE in her
     issue ledger (the self-repair loop takes it from there) and links it,
     if it passes issue_gate (yjng: a pattern or a real place in her code;
     never a finding nothing was looked up for), else keeps it as a lesson;
     a LESSON becomes a note, and the question with the call that would
     have answered it becomes a selector example (A2 reads those).
  2. Verify — code's alone. The original question is asked again as a
     private turn (source "api": nothing is posted, nothing wakes, the audit
     skips it), the checking call is run again, and finding_grounding
     compares. An answer the source holds up marks the finding verified; one
     it doesn't stays, with a note of what she said this time. A verified
     finding tells its issue (fixed once no linked finding is active), and
     the bridge closes the bead.

A finding without the question it answered (written before C4) is reviewed
but can't be replayed; it says so. A finding about the conversation itself
(fhp1, SAMVEGA_REPLAY_CONVERSATION) is checked against that conversation's
record instead of being re-asked where nothing was said.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
import uuid
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("GAIA.SamvegaReview")

MAX_PER_RUN = 3
REPLAY_PREFIX = "samvega-replay-"
CORE_URL = os.environ.get("GAIA_CORE_SELF_URL", "http://localhost:6415")

SYSTEM = ("You are GAIA. You are asleep, reading one of your own mistakes: something you said that "
          "the source did not hold up.")

INSTRUCTION = """Write one of these:

LESSON: what you should have done instead, in one sentence

or, when it will keep happening until something in how you work is changed:
ISSUE: a short title
SYMPTOM: what went wrong, in one sentence
CAUSE: your guess at the cause, naming the file or function if you know it, or unknown

or, only if the source above does not actually contradict what you said:
DISMISS: why the finding is wrong"""

_FIELD = re.compile(r"^\s*[-*]?\s*\**(LESSON|ISSUE|SYMPTOM|CAUSE|DISMISS)\**\s*:\**\s*(.*)$", re.I)


def view(f: dict) -> str:
    """The finding as she reads it."""
    lines = [f"Finding {f['id']} ({f['status']}), {f.get('when', '')} in {f.get('where', '')}."]
    if f.get("question"):
        lines.append(f"You were asked: {f['question'][:400]}")
    said = (f.get("message_ref") or {}).get("said") or f.get("you_said") or ""
    lines.append(f"You said: {said[:600]}")
    if f.get("claim"):
        lines.append(f"The part that didn't hold up: {f['claim'][:300]}")
    if f.get("checked_with"):
        lines.append(f"Checked with: {f['checked_with']}")
    if f.get("evidence"):
        shows = re.sub(r"\s+", " ", f["evidence"])[:1200]
        lines.append(f"The source shows: {shows}")
    if f.get("turn_looked_up") is False:
        lines.append("In that turn you looked nothing up before answering.")
    return "\n".join(lines)


def parse(answer: str) -> Dict[str, str]:
    """{'kind': lesson|issue|dismiss, ...fields}; {} if none."""
    out: Dict[str, str] = {}
    for line in (answer or "").splitlines():
        m = _FIELD.match(line)
        if m and m.group(2).strip():
            out.setdefault(m.group(1).lower(), m.group(2).strip())
    for kind in ("dismiss", "issue", "lesson"):
        if out.get(kind):
            return {"kind": kind, **out}
    return {}


def issue_gate(f: dict, decision: Dict[str, str], repo_root=None) -> tuple:
    """Whether an ISSUE she wrote is filed (yjng). Returns ("issue" | "lesson" |
    "dismiss", why). One wrong answer is a lesson; an issue needs a pattern
    (another finding like it, or this one counted twice) or a place in her code
    she names that exists. A finding the source never checked (the turn's
    world-state block only, nothing looked up) isn't filed at all: about the
    world it is dismissed (a4rr, pxjv); about her, a lesson."""
    from gaia_common.utils import samvega_ledger as ledger
    from gaia_core.cognition.finding_grounding import about_her, has_lookup
    if not has_lookup(f.get("evidence") or ""):
        if about_her(f.get("claim") or ""):
            return "lesson", "nothing was looked up, so this is not filed as an issue"
        return "dismiss", ("the only source was the turn's world-state block (clock, recent messages); "
                           "nothing was looked up, so nothing contradicted what she said")
    if (f.get("count") or 1) > 1:
        return "issue", "it happened more than once"
    rel = ledger.related(f["id"])
    if rel:
        return "issue", f"related findings: {', '.join(rel[:5])}"
    try:
        from gaia_common.utils import codemind_issues as C
        hit = C.where({"suspected_cause": decision.get("cause") or ""}, repo_root)
    except Exception:  # noqa: BLE001 - no repo to look in: no place
        hit = None
    if hit:
        return "issue", f"names {hit[0].name}" + (f":{hit[1]}" if hit[1] else "")
    return "lesson", "one finding, and no file or function in her code named"


def _act(f: dict, decision: Dict[str, str], shown: str) -> str:
    from gaia_common.utils import samvega_ledger as ledger
    from gaia_common.utils import selector_examples
    fid, kind = f["id"], decision.get("kind")
    q, call = f.get("question") or "", f.get("checked_with") or ""
    gated = ""
    if kind == "issue":
        kind, gated = issue_gate(f, decision)
        if kind == "dismiss":
            r = ledger.set_status(fid, "dismissed", reason=f"Not filed as an issue: {gated}.",
                                  by="samvega review", as_code=True)
            return "dismissed (gate)" if r.get("ok") else f"dismiss refused: {r.get('error')}"
        if kind == "lesson":
            decision = {**decision, "lesson": f"{decision.get('symptom') or decision['issue']} "
                                              f"(written as an issue; kept as a lesson: {gated})"}
    if kind == "dismiss":
        r = ledger.set_status(fid, "dismissed", reason=decision["dismiss"], by="GAIA (samvega review)")
        return "dismissed" if r.get("ok") else f"dismiss refused: {r.get('error')}"
    if q and call:
        selector_examples.add(q, call, source="samvega", ref=fid)
    if kind == "lesson":
        ledger.note(fid, f"Lesson: {decision['lesson']}", by="GAIA (samvega review)")
        if f["status"] in ("open", "amended"):
            ledger.set_status(fid, "investigating", reason="lesson recorded; waiting for a replay to verify",
                              by="GAIA (samvega review)")
        return "lesson (gate)" if gated else "lesson"
    # issue
    from gaia_common.utils import issue_ledger as L
    from gaia_core.cognition.finding_grounding import has_lookup
    said_line = next((ln for ln in shown.splitlines() if ln.startswith("You said:")), "")
    src_line = next((ln for ln in shown.splitlines() if ln.startswith("The source shows:")), "")
    # yjng: what was checked, line by line. Her words are checked when the
    # message she sent is on record; the source when a call actually returned
    # it. (These lines were shown to her by this code, so matching them
    # against what she was shown was true by construction.)
    marks = {said_line: bool((f.get("message_ref") or {}).get("said")),
             src_line: has_lookup(f.get("evidence") or "")}
    evidence = [e for e in (said_line, src_line) if e]
    r = L.file_issue(decision["issue"], decision.get("symptom") or decision["issue"], evidence,
                     suspected_cause=decision.get("cause") or "unknown", source="samvega",
                     original_prompt=q, evidence_checked=[marks[e] for e in evidence])
    if not r.get("ok"):
        ledger.note(fid, f"Issue not filed: {r.get('error')}", by="samvega review")
        return f"issue refused: {r.get('error')}"
    ledger.set_status(fid, "investigating", reason=f"issue {r['id']}: {decision['issue']}",
                      by="GAIA (samvega review)", issue_id=r["id"])
    return f"issue {r['id']}" + (" (already open)" if r.get("duplicate") else "")


# ── Verify by replay ────────────────────────────────────────────────────

def replay_answer(question: str, timeout: float = 240) -> str:
    """Ask the question again as a private turn and return the reply."""
    packet = {
        "version": "v0.4",
        "header": {
            "session_id": f"{REPLAY_PREFIX}{uuid.uuid4().hex[:12]}",
            "packet_id": str(uuid.uuid4()),
            "persona": {"persona_id": "gaia", "role": "assistant"},
            "output_routing": {"primary": {"destination": "api"}, "source_destination": "api",
                               "addressed_to_gaia": True},
        },
        "content": {"original_prompt": question},
        "governance": {"security_scan": {"ran": True, "passed": True, "injection_score": 0.0},
                       "context_pool": False},
    }
    req = urllib.request.Request(f"{CORE_URL}/process_packet", data=json.dumps(packet).encode("utf-8"),
                                 method="POST", headers={"Content-Type": "application/json"})
    out: List[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if ev.get("type") == "token":
                out.append(ev.get("value", ""))
            elif ev.get("type") == "reply_done":
                break
    return re.sub(r"^\s*\[[^\]\n]{1,40}\]\s*", "", "".join(out)).strip()


def run_call(call: str) -> str:
    """Run the finding's checking call again (read-only calls only)."""
    from gaia_common.utils.selector_examples import parse_call
    from gaia_common.utils.tool_call_parser import tool_result_text
    from gaia_core.cognition.finding_grounding import _read_only
    from gaia_core.utils.mcp_client import call_jsonrpc
    parsed = parse_call(call)
    if not parsed or not _read_only(parsed["tool"], parsed["params"]):
        return ""
    rpc = call_jsonrpc(method=parsed["tool"], params=parsed["params"])
    if not rpc.get("ok"):
        return ""
    res = (rpc.get("response") or {}).get("result", rpc.get("response"))
    if isinstance(res, dict) and res.get("ok") is False:
        return ""
    return tool_result_text(res, limit=3000)


def verify(f: dict, replay: Callable[[str], str] = replay_answer,
           rerun: Callable[[str], str] = run_call, confirm_generate=None) -> str:
    from gaia_common.utils import samvega_ledger as ledger
    from gaia_core.cognition import finding_grounding as fg
    q, call = f.get("question") or "", f.get("checked_with") or ""
    if not q or not call:
        return "no question or checking call to replay"
    if _conversation_scoped(f):
        return _verify_from_conversation(f, confirm_generate)
    try:
        answer = replay(q)
    except Exception as e:
        logger.info("Samvega review: replay of %s failed: %s", f["id"], e)
        return "replay failed"
    evidence = rerun(call)
    if not answer or not evidence:
        return "replay inconclusive"
    if fg.confirm(answer, answer, evidence, q, confirm_generate) == fg.CONFIRMED:
        ledger.note(f["id"], f"Replay: still not what {call} shows: \"{answer[:200]}\"", by="replay")
        return "still wrong"
    ledger.set_status(f["id"], "verified", reason=f"Replay: \"{answer[:200]}\" agrees with {call}.",
                      by="replay", as_code=True)
    _report_to_issue(f, answer, call)
    return "verified"


REPLAY_SOURCE = "samvega_replay"


def _conversation_scoped(f: dict) -> bool:
    """fhp1 (SAMVEGA_REPLAY_CONVERSATION): a finding about the conversation
    ("Wasn't it Chief Maddox?" in their story) isn't re-asked in a fresh
    session: with nothing said there, the replay answered from elsewhere and
    named a TV show as the source."""
    try:
        from gaia_core.cognition import conversation_grounding as cg
    except Exception:
        return False
    if not cg.replay_scope_enabled():
        return False
    if (f.get("checked_with") or "") == cg.CALL_LABEL:
        return True
    sid = (f.get("message_ref") or {}).get("session_id") or f.get("session_id") or ""
    q = _asked(f.get("question") or "")
    hist = [h for h in cg.archive_history(sid) if (h.get("content") or "").strip() != q] if sid else []
    return cg.conversation_scoped(q, f.get("claim") or "", hist)


def _asked(question: str) -> str:
    """The question without the speaker's name in front ("Azrael: ...")."""
    return re.sub(r"^[A-Z][\w .'-]{0,30}:\s+", "", (question or "").strip())


def _verify_from_conversation(f: dict, confirm_generate=None) -> str:
    """Checked against the record of the conversation it came from (its
    session's archived exchanges), not by a replay."""
    from gaia_common.utils import samvega_ledger as ledger
    from gaia_core.cognition import conversation_grounding as cg
    from gaia_core.cognition import finding_grounding as fg
    q = _asked(f.get("question") or "")
    claim = f.get("claim") or (f.get("message_ref") or {}).get("said") or f.get("you_said") or ""
    sid = (f.get("message_ref") or {}).get("session_id") or f.get("session_id") or ""
    if not sid or not claim:
        return "not replayed: about the conversation, and its session isn't on record"
    ev = cg.conversation_evidence(sid, f"{claim} {q}", None, exclude=(q,))
    if not ev:
        return "not replayed: about the conversation, and its record says nothing on it"
    status = fg.confirm(claim, claim, ev, q, confirm_generate)
    if status == fg.REJECTED:
        ledger.set_status(f["id"], "dismissed", by="replay", as_code=True,
                          reason=f"About the conversation: its record holds \"{claim[:160]}\"; "
                                 f"the source it was checked with ({f.get('checked_with')}) couldn't speak to it.")
        return "dismissed (the conversation holds it)"
    if status == fg.CONFIRMED:
        ledger.note(f["id"], f"Checked against the conversation: it doesn't hold \"{claim[:200]}\"", by="replay")
        return "still wrong (the conversation)"
    return "not replayed: about the conversation, and its record doesn't settle it"


def _report_to_issue(f: dict, answer: str, call: str) -> None:
    """yjng: a verified finding tells its issue, so the bridge can close the
    bead: fixed (source samvega_replay) once no finding linked to it is still
    active, a note while some are."""
    from gaia_common.utils import issue_ledger as L
    from gaia_common.utils import samvega_ledger as ledger
    iid = f.get("issue_id")
    if not iid:
        return
    try:
        issue = L.get_issue(iid).get("issue")
        if not issue or issue.get("status") in ("fixed", "wontfix"):
            return
        still = [fid for fid, st in ledger.linked(iid) if fid != f["id"] and st in ledger.ACTIVE]
        said = f"Replay verified {f['id']}: asked again, she said \"{answer[:160]}\", which agrees with {call}."
        if still:
            L.note_issue(iid, f"{said} Still active: {', '.join(still)}.")
        else:
            L.set_status(iid, "fixed", note=f"{said} No linked finding is still active.", source=REPLAY_SOURCE)
    except Exception:  # noqa: BLE001 - the finding is verified either way
        logger.debug("Samvega review: issue update for %s failed", f["id"], exc_info=True)


def _replayable(f: dict) -> bool:
    return bool((f.get("question") or "") and (f.get("checked_with") or ""))


def settle(f: dict) -> str:
    """c6z9: an investigating finding with no question and checking call to
    replay can never be verified, and kept the oldest slots of every run
    (60 runs, the same three findings; seven open ones behind them never
    reviewed). It ends the way it can: one linked to an issue follows the
    issue; a lesson with nothing to check it against is kept as noted."""
    from gaia_common.utils import samvega_ledger as ledger
    iid = f.get("issue_id")
    if iid:
        try:
            from gaia_common.utils import issue_ledger as L
            st = (L.get_issue(iid).get("issue") or {}).get("status")
        except Exception:  # noqa: BLE001 - it waits, as before
            st = None
        if st == "fixed":
            ledger.set_status(f["id"], "fixed", by="samvega review", as_code=True,
                              reason=f"Its issue {iid} was fixed; there is no question and checking call "
                                     "to replay it with.")
            return f"fixed with its issue {iid}"
        if st == "wontfix":
            ledger.set_status(f["id"], "noted", by="samvega review", as_code=True,
                              reason=f"Its issue {iid} won't be fixed; kept, not acted on.")
            return f"noted (issue {iid} won't be fixed)"
        return f"waits on issue {iid}"
    ledger.set_status(f["id"], "noted", by="samvega review", as_code=True,
                      reason="Lesson kept. There is no question and checking call to replay, so nothing "
                             "can verify it; kept, not acted on.")
    return "noted (lesson kept; nothing to replay)"


def run(generate: Callable[[str, str], str], *, replay: Callable[[str], str] = replay_answer,
        rerun: Callable[[str], str] = run_call, check_interrupted: Callable[[], None] = lambda: None,
        max_findings: int = MAX_PER_RUN, confirm_generate=None) -> dict:
    """Review and verify up to `max_findings` active findings that can move,
    oldest first. One that can't be replayed is settled (settle) and takes
    no slot."""
    from gaia_common.utils import samvega_ledger as ledger
    active = list(reversed(ledger.list_findings(status="active", limit=200)["findings"]))
    done, settled = [], []
    for row in active:
        if len(done) >= max_findings:
            break
        check_interrupted()
        f = ledger.show(row["id"])
        if not f.get("ok"):
            continue
        if f["status"] == "investigating" and not _replayable(f):
            what = settle(f)
            if not what.startswith("waits on"):
                logger.info("Samvega review %s: %s", f["id"], what)
            settled.append({"id": f["id"], "settled": what})
            continue
        outcome = {"id": f["id"], "status": f["status"]}
        if f["status"] in ("open", "amended"):
            shown = view(f)
            decision = parse(generate(SYSTEM, f"{shown}\n\n{INSTRUCTION}") or "")
            outcome["review"] = _act(f, decision, shown) if decision else "no answer"
            f = ledger.show(f["id"])
        if f.get("status") in ("amended", "investigating", "fixed"):
            outcome["verify"] = verify(f, replay, rerun, confirm_generate)
        logger.info("Samvega review %s: %s", f["id"], outcome)
        done.append(outcome)
    return {"reviewed": done, "settled": settled, "active": len(active)}
