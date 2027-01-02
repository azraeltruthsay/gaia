"""A missed message is found once, by her pick, checked by code."""
import pytest

from gaia_core.cognition import missed_sweep as ms


@pytest.fixture(autouse=True)
def _monologue_log(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_DIR", str(tmp_path))


def A(n):
    """Her answer in the inner-monologue form."""
    return f"THOUGHT: hmm\nANSWER: {n}"

NOW = 1795058746.0  # 2026-11-19T03:25:46Z


def _h(*rows):
    return [{"role": r, "content": c, "timestamp": t} for r, c, t in rows]


H = _h(("assistant", "Andy, could you share the /in/ link?", "2026-11-19T03:20:00+00:00"),
       ("user", "Nick: lol", "2026-11-19T03:21:00+00:00"),
       ("user", "Andy: Try this linkedin.com/in/x", "2026-11-19T03:22:00+00:00"),
       ("user", "Azrael: she's restarting", "2026-11-19T03:22:30+00:00"))


def test_pick_and_only_once(tmp_path):
    seen = []
    gen = lambda m: seen.append(m) or A(2)
    p = ms.pick_missed(H, "s", gen, now=NOW, base=tmp_path)
    assert p["speaker"] == "Andy" and p["text"] == "Try this linkedin.com/in/x"
    user = seen[0][1]["content"]
    assert 'My last message in the channel was: "Andy, could you share' in user
    assert user.startswith("(My own thought") and "inner monologue" in seen[0][0]["content"]
    assert ms.pick_missed(H, "s", gen, now=NOW, base=tmp_path) is None   # looked at once


def test_none_and_out_of_range(tmp_path):
    assert ms.pick_missed(H, "a", lambda m: A("NOTHING"), now=NOW, base=tmp_path) is None
    assert ms.pick_missed(H, "b", lambda m: A(7), now=NOW, base=tmp_path) is None
    assert ms.pick_missed(H, "c", lambda m: "", now=NOW, base=tmp_path) is None
    assert ms.pick_missed(H, "f", lambda m: "2", now=NOW, base=tmp_path) is None   # no form: no pick


def test_old_and_approval_messages_skipped(tmp_path):
    h = _h(("assistant", "Enter the code.", "2026-11-19T03:20:00+00:00"),
           ("user", "Azrael: 123456", "2026-11-19T03:21:00+00:00"),
           ("user", "Nick: ancient", "2026-11-19T01:00:00+00:00"))
    called = []
    assert ms.pick_missed(h, "d", lambda m: called.append(1) or A(1), now=NOW, base=tmp_path) is None
    assert not called


def test_answered_messages_not_considered(tmp_path):
    h = H + _h(("assistant", "Got it.", "2026-11-19T03:23:00+00:00"))
    called = []
    assert ms.pick_missed(h, "e", lambda m: called.append(1) or A(1), now=NOW, base=tmp_path) is None
    assert not called


# 2027-01-02: two people talking to each other; her picture held only the
# questions that said "you", so it read as questions to her.
ROOM = _h(("assistant", "Glad that helped.", "2026-11-19T03:00:00+00:00"),
          ("user", "Pim: So starting at knowing nothing, you guys have any suggestions for learning AI?",
           "2026-11-19T03:10:00+00:00"),
          ("user", "Tova: I've been making a card opening game with AI", "2026-11-19T03:12:00+00:00"),
          ("user", "Pim: Nice, card games could have legs.", "2026-11-19T03:14:00+00:00"),
          ("user", "Pim: if there are things you guys found helpful I'd like to learn that stuff.",
           "2026-11-19T03:16:00+00:00"))


def test_she_sees_the_whole_stretch_not_only_the_questions(tmp_path):
    seen = []
    ms.pick_missed(ROOM, "room", lambda m: seen.append(m) or A("NOTHING"), now=NOW, base=tmp_path)
    user = seen[0][1]["content"]
    assert "Tova: I've been making a card opening game" in user and "Pim: Nice, card games" in user
    assert "1. Pim: So starting" in user and "4. Pim: if there are things" in user


def test_a_pick_must_be_a_message_that_might_be_for_her(tmp_path):
    # 2 is Tova's remark to the room: listed for context, never answered
    assert ms.pick_missed(ROOM, "r2", lambda m: A(2), now=NOW, base=tmp_path) is None
    p = ms.pick_missed(ROOM, "r3", lambda m: A(4), now=NOW, base=tmp_path)
    assert p["speaker"] == "Pim" and p["text"].startswith("if there are things")
