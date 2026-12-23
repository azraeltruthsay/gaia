"""9nxd: a reply that claims an action must match a tool that did it."""

import time

import pytest

from gaia_core.cognition import action_claims as AC
from gaia_core.cognition import outcome_ledger as OL


def _call(tool, action="", ok=True):
    return (time.time(), tool, action, ok)


@pytest.mark.parametrize("reply", [
    "Noted: gi-000000 — Checked Again",
    "Noted in the issue ledger. ——\nGI-000000: checked again",
    "Sure. Saved to your memory palace.",
    "The note was added successfully.",
    "I've added a note saying 'checked again' to that issue.",
    "Done, I saved it to my memory.",
    "Your reminder has been scheduled.",
    "Your note is now saved.",
    "It was recorded successfully in the ledger.",
])
def test_claims_seen(reply):
    assert AC.claims(reply)


@pytest.mark.parametrize("reply", [
    "I'll add that note once you tell me which issue.",
    "I haven't saved anything yet.",
    "The note wasn't added: I couldn't find that issue.",
    "Python was created in 1991 by Guido van Rossum.",
    "Steady, thanks. How are you doing?",
    "Noted. Anything else?",
    "Added sugar is the main culprit here.",
    "Run `git commit` and it is committed.\n```\nfile was written\n```",
    "> The note was added successfully\nThat line is from your log.",
])
def test_no_claim(reply):
    assert not AC.claims(reply)


def test_9nxd_turns_are_corrected():
    # turn 1: no tool at all; turn 2: only a memory lookup
    first = AC.check("Noted: gi-000000 — Checked Again", [])
    assert first and not first["failed"] and "didn't actually" in AC.correction(first)
    second = AC.check("The note was added successfully.", [_call("knowledge", "memory")])
    assert second and "didn't actually" in AC.correction(second)


def test_a_write_that_ran_backs_the_claim():
    assert AC.check("The note was added successfully.", [_call("issue", "note")]) is None
    assert AC.check("I've saved it.", [_call("add_document")]) is None  # told fact, code-made call


def test_failed_write_named_in_correction():
    r = AC.check("I've added the note.", [_call("issue", "note", ok=False), _call("web", "search")])
    assert r["failed"] == ["issue(note)"]
    assert "issue(note) failed" in AC.correction(r)


@pytest.mark.parametrize("tool,action,write", [
    ("issue", "note", True), ("issue", "list", False), ("knowledge", "memory", False),
    ("knowledge", "add", True), ("file", "write", True), ("file", "read", False),
    ("web", "search", False), ("introspect", "turns", False), ("palace", "store", True),
    ("palace_recall_lookup", "", False), ("add_document", "", True), ("list_files", "", False),
])
def test_is_write(tool, action, write):
    assert AC.is_write(tool, action) is write


def test_ledger_keeps_session_tools_even_when_file_off(monkeypatch, tmp_path):
    monkeypatch.setenv("OUTCOME_LEDGER_ENABLED", "0")
    OL.record("tool_execution", "s-9nxd", "p1", tool="issue", action="note", ok=True)
    OL.record("tool_execution", "s-9nxd", "p1", tool="web", action="search", ok=False, gate="rejected")
    calls = OL.session_tools("s-9nxd")
    assert [(c[1], c[2], c[3]) for c in calls] == [("issue", "note", True)]
    assert OL.session_tools("s-9nxd", within_s=-1) == []


def test_mcp_call_noted_for_the_turn(monkeypatch):
    from gaia_core.models import turn_context
    from gaia_core.utils import mcp_client
    monkeypatch.setattr(mcp_client, "_call_jsonrpc",
                        lambda m, p, e=None, t=None: {"ok": True, "response": {"result": {"ok": False}}})
    turn_context.set_turn("s-mcp-9nxd", "t1")
    try:
        mcp_client.call_jsonrpc("add_document", {"fact": "x"})
    finally:
        turn_context.clear_turn()
    mcp_client.call_jsonrpc("add_document", {"fact": "y"})  # no turn: not noted
    assert [(c[1], c[3]) for c in OL.session_tools("s-mcp-9nxd")] == [("add_document", False)]


import pytest as _pytest


@_pytest.mark.parametrize("reply", [
    "Sent to the Grotto (palace_id: 2026-11-12_8fddd0dba2). He'll see it immediately.",
    "It's in the Grotto now (palace_id: 2026-11-12_8fddd0dba2). He'll see it immediately.",
    "I've posted it for him.",
])
def test_saying_it_reached_someone_needs_a_post(reply):
    """2026-11-12: asked to post in the Grotto she stored a palace note; the
    write backed the claim. A send claim needs a call that sends."""
    from gaia_core.cognition import action_claims as ac
    palace = [(0.0, "palace", "store", True)]
    result = ac.check(reply, palace)
    assert result and result.get("sent")
    assert "didn't actually send" in ac.correction(result)
    assert ac.check(reply, palace + [(1.0, "discord", "post", True)]) is None


@_pytest.mark.parametrize("reply", [
    "Thanks for the letter you sent me.", "We went through it together.",
    "The episode was posted last week, they said.",
])
def test_ordinary_words_are_not_send_claims(reply):
    from gaia_core.cognition import action_claims as ac
    assert ac.check(reply, [(0.0, "palace", "store", True)]) is None


def test_what_i_sent_is_not_a_claim():
    """Web chat 2026-12-06: 'a mismatch in what I sent' drew 'Nothing that
    posts a message ran'."""
    from gaia_core.cognition import action_claims as a
    r = ("I made the change request, but the manage tool reported an unexpected response — either my "
         "syntax was off or there's a mismatch in what I sent.")
    assert a.check(r, [(0, "manage", "change_request", False)]) is None
    assert a.check("I sent it to the Grotto.", []) is not None
    assert a.claims("The file that I added is gone") == []


# --- av4l: a failed call is not a check -------------------------------------

@pytest.mark.parametrize("reply", [
    "I checked the recent history and found nothing about that.",
    "I've looked through the logs; nothing stands out.",
    "I just searched for it, no luck.",
    "I looked it up and the answer is 42.",
    "I double-checked the turn list.",
])
def test_check_claims_seen(reply):
    assert AC.check_claims(reply)


@pytest.mark.parametrize("reply", [
    "I haven't checked the history yet.",
    "I couldn't check that: the call failed.",
    "I'll look into it.",
    "That's what I checked, as you asked earlier." ,
    "> I checked the history\nThat line is from your log.",
])
def test_check_claims_not_seen(reply):
    assert not AC.check_claims(reply)


def test_av4l_failed_lookup_is_not_a_check():
    t0 = time.time()
    r = AC.check("I checked the recent history and found nothing.",
                 [_call("introspect", "trace", ok=False)], since=t0 - 1)
    assert r and r["checked"] and r["failed"] == ["introspect(trace)"]
    fix = AC.correction(r)
    assert "didn't actually check" in fix and "introspect(trace) failed" in fix


def test_av4l_a_lookup_that_worked_backs_the_check():
    t0 = time.time()
    calls = [_call("introspect", "trace", ok=False), _call("introspect", "turns")]
    assert AC.check("I checked the recent history.", calls, since=t0 - 1) is None


def test_av4l_only_this_turns_calls_count():
    old = (time.time() - 600, "web", "search", True)   # an earlier turn's lookup
    r = AC.check("I checked and there's nothing new.", [old, _call("introspect", "trace", ok=False)],
                 since=time.time() - 5)
    assert r and r["checked"]


def test_av4l_no_call_at_all_is_not_judged():
    # she may mean the conversation in front of her
    assert AC.check("I checked the history above: you asked about the kettle.", [], since=time.time()) is None


def test_av4l_failed_continuation_says_it_failed():
    from gaia_common.utils.tool_call_parser import tool_answer_messages
    ok = tool_answer_messages("What did we talk about?", "introspect(turns)", "- the kettle")
    bad = tool_answer_messages("What did we talk about?", "introspect(trace)",
                               "Unknown action 'trace' for domain 'introspect'.", failed=True)
    assert "returned the following" in ok[1]["content"]
    assert "returned" not in bad[1]["content"]
    assert "FAILED" in bad[1]["content"] and "nothing was checked" in bad[1]["content"]
    assert bad[0] == ok[0]   # still the tool-answer shape (is_tool_answer)


def test_av4l_ledger_inner_failure_does_not_back(monkeypatch):
    # an inline call whose result says ok: false is recorded as failed
    monkeypatch.setenv("OUTCOME_LEDGER_ENABLED", "0")
    OL.record("tool_execution", "s-av4l", "p1", tool="introspect", action="trace", ok=False)
    t0 = time.time() - 1
    r = AC.check("I've looked through the recent history.", OL.session_tools("s-av4l"), since=t0)
    assert r and r["checked"]


# --- av4l follow-ups: second mind, routed path, log wording -----------------

def test_av4l_log_names_what_was_missing():
    checked = AC.check("I checked the turn list.", [_call("introspect", "trace", ok=False)],
                       since=time.time() - 5)
    assert AC.unbacked_by(checked) == "no lookup that worked"
    assert AC.unbacked_by(AC.check("Noted: the kettle is blue.", [])) == "no write"
    assert AC.unbacked_by(AC.check("Noted: the kettle is blue.",
                                   [_call("knowledge", "add", ok=False)])) == "no write that worked"


def test_av4l_second_mind_ran_tool_is_a_call_that_worked():
    # main.py hands the second mind the calls that worked (_tool_evidence),
    # not every call's text: a failed call backs no tool result she writes out
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "gaia_core" / "main.py").read_text()
    assert "session_id, bool(_tool_evidence), bool(_sources))" in src
    assert "session_id, bool(_tool_texts_for_observer), bool(_sources))" not in src
    assert "with no write behind it" not in src


def test_av4l_second_mind_fake_result_after_a_failed_call():
    from gaia_core.cognition import second_mind as sm
    fake = sm.check("Look at the trace", "<tool_result>{\"turns\": 3}</tool_result> Three turns.",
                    "", lambda p: "")
    assert fake["verdict"] == "fake_tool_result"
    # every call failed -> ran_tool False -> the follow-up is said
    assert sm.is_necessary("Look at the trace", fake, ran_tool=False, had_source=True)
    said = sm._plain_followup(fake)
    assert "no tool ran" not in said and "no tool call returned it" in said


def _routed_packet(value):
    from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
    return CognitionPacket(
        content=Content(original_prompt="What did the trace show?", data_fields=[DataField(
            key="tool_result", type="tool_execution_result", source="mcp_client", value=value)]),
        intent=Intent(user_intent="question"))


def test_av4l_routed_failure_is_framed_as_failed():
    from gaia_core.utils import prompt_builder
    msgs = prompt_builder.build_from_packet(_routed_packet(
        {"tool": "introspect", "params": {"action": "trace"}, "success": False, "output": None,
         "error": "Unknown action 'trace' for domain 'introspect'."}))
    user = msgs[1]["content"]
    assert user.startswith("introspect(trace) FAILED")
    assert "returned" not in user and "Unknown action 'trace'" in user


def test_av4l_routed_inner_ok_false_is_framed_as_failed():
    from gaia_core.utils import prompt_builder
    msgs = prompt_builder.build_from_packet(_routed_packet(
        {"tool": "worldbuild", "params": {"action": "search"}, "success": True,
         "output": {"ok": False, "error": "no entry named Bramblewick"}}))
    assert "worldbuild(search) FAILED" in msgs[1]["content"]


def test_av4l_routed_success_still_returned():
    from gaia_core.utils import prompt_builder
    msgs = prompt_builder.build_from_packet(_routed_packet(
        {"tool": "introspect", "params": {"action": "turns"}, "success": True,
         "output": {"ok": True, "turns": ["asked about the kettle"]}}))
    assert msgs[1]["content"].startswith("introspect(turns) returned the following.")


def test_av4l_campaign_lookup_inner_failure_is_not_ok(monkeypatch):
    from types import SimpleNamespace
    from gaia_core.cognition.turn import tool_routing
    from gaia_core.cognition import campaign_scope as cs
    monkeypatch.setattr(cs, "campaign_entries_in", lambda t: ["Bramblewick"])
    monkeypatch.setattr(cs, "asks_for_change", lambda t: False)
    monkeypatch.setattr(tool_routing.mcp_client, "call_jsonrpc", lambda m, p: {
        "ok": True, "response": {"result": {"ok": False, "error": "campaign not loaded"}}})
    monkeypatch.setenv("OUTCOME_LEDGER_ENABLED", "0")
    pkt = SimpleNamespace(content=SimpleNamespace(data_fields=[]), header=SimpleNamespace(packet_id="p-av4l"))
    t0 = time.time() - 1
    tool_routing.campaign_lookup(pkt, "Who is Bramblewick?", "s-av4l-camp")
    v = pkt.content.data_fields[0].value
    assert v["success"] is False and v["error"] == "campaign not loaded"
    r = AC.check("I checked the campaign notes.", OL.session_tools("s-av4l-camp"), since=t0)
    assert r and r["checked"] and r["failed"] == ["worldbuild(search)"]
