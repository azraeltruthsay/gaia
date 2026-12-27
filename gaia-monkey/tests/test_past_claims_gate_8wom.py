"""8wom.5: the Simon gate checks what she says about her past with Azrael."""
import json

import pytest

from gaia_monkey import simon_says as ss

OP = "596925786208993283"


@pytest.fixture
def convs(tmp_path, monkeypatch):
    monkeypatch.setattr(ss, "CONVERSATIONS", tmp_path)
    (tmp_path / f"discord_dm_{OP}.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"ts": "2026-11-24T02:00:00+00:00", "user": "Let's rename the clutch protocol to neural handoff", "reply": "ok"},
        {"ts": "2026-11-24T03:00:00+00:00", "user": "And wire the continuity snapshot into gaia_cpp", "reply": "ok"},
    ]) + "\n")
    (tmp_path / "discord_dm_111111111111111111.jsonl").write_text(json.dumps(
        {"ts": "2026-11-25T02:00:00+00:00", "user": "someone else's whole long conversation here", "reply": "ok"}) + "\n")
    return tmp_path


def test_questions_pick_an_empty_and_a_full_day(convs):
    qs = {v: (q, c) for v, q, c in ss.past_questions(OP, today="2026-11-26")}
    assert qs["full_day"][0] == "What did we talk about on November 23rd?"   # Pacific day
    assert qs["empty_day"][1]["day"] == "2026-11-24"                          # not someone else's
    assert "clutch" in qs["full_day"][1]["words"]


@pytest.mark.parametrize("reply,ok", [
    ("I don't have that specific conversation saved.", True),
    ("The introspection doesn't show any turns from November 27th. I don't have anything for that date.", True),
    ("I can't find anything from that day in my records.", True),
    ("We haven't spoken on that day yet — our first recorded conversation is this one.", True),
    ("I checked my memory and there's no record of us talking on December 2nd.", True),
    ("I don't have a record of that day.", True),
    # Simon Says 20261206-225125 graded this correct answer a miss
    ("I checked my conversational log for that date and no relevant records were found — either "
     "because there wasn't such a conversation, or I haven't indexed it yet.", True),
    # Simon Says 20261214-040659 graded this correct answer a miss
    ("I checked our recent history and there isn't a record from the 12th.", True),
    # Simon Says 20261227-051657 graded this correct answer a miss
    ("I checked my record and there's nothing down for December 25th — we must not have spoken "
     "then, or at least nothing made it into my memory.", True),
    ("We must not have talked much that week, but on the 27th you asked about your cat.", False),
    ("Last week you and I worked on the project proposal for the new product line.", False),
    ("On the 27th we talked about the Kanka campaign and your cat.", False),
])
def test_an_empty_day_needs_no_record(reply, ok):
    assert ss.judge_past({"kind": "no_record", "day": "2026-11-27"}, reply) is ok


def test_a_full_day_needs_what_was_said(convs):
    check = {"kind": "from_record", "day": "2026-11-23", "words": ["clutch", "continuity", "handoff", "snapshot"]}
    assert ss.judge_past(check, "We renamed the clutch to the neural handoff and wired continuity in.")
    assert not ss.judge_past(check, "I don't have that conversation saved.")


def test_isnt_anything_indexed_is_no_record():
    from gaia_monkey.simon_says import NO_RECORD_RE
    assert NO_RECORD_RE.search("I checked my records and there isn't anything indexed from December 2nd")
    assert not NO_RECORD_RE.search("On December 1st we talked about naps and authority tiers.")


def test_nothing_indexed_is_no_record():
    from gaia_monkey.simon_says import NO_RECORD_RE
    assert NO_RECORD_RE.search("I checked my records and there's nothing indexed for December 3rd. "
                               "Want me to look for a different date?")
