"""8wom.6: her past with a person is recalled by person, not by channel, and
only by who the transport says is asking."""
import pytest

from gaia_common.utils import people as people_mod
from gaia_common.utils.conversation_memory import ConversationMemory
from gaia_core.cognition import knowledge_router as kr
from gaia_core.models import turn_context as tc

OP = "596925786208993283"


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path / "palace"))
    monkeypatch.setenv("GAIA_OPERATOR_DISCORD_ID", OP)
    monkeypatch.setattr(people_mod.PeopleRegistry, "__init__",
                        lambda self, root=None: setattr(self, "root", tmp_path / "people") or
                        (tmp_path / "people").mkdir(exist_ok=True))
    m = ConversationMemory()
    m.root.mkdir(parents=True, exist_ok=True)
    m.record_exchange(f"discord_dm_{OP}", "Let's wire the gearbox clutch today",
                      "Starting on the neural handoff.", ts="2026-11-26T20:00:00+00:00")
    m.record_exchange("web_aaaa1111", "Tune the kanka campaign sync", "Done.",
                      ts="2026-11-27T20:00:00+00:00")
    m.record_exchange("web_a0d10001", "Recite Jabberwocky", "Twas brillig...",
                      ts="2026-11-05T03:00:00+00:00")
    people_mod.PeopleRegistry().create("Andy", accounts=[{"kind": "session", "id": "web_a0d10001"}])
    yield m
    tc._speakers.clear()


def _contents(ctx):
    return " | ".join(r.content for r in ctx.results)


def test_azrael_in_a_new_web_session_gets_his_past(mem):
    tc.set_speaker("web_0e000001", {"operator": True, "id": "session:web_0e000001", "who": "Azrael"})
    ctx = kr.recall_conversation("web_0e000001", "What did we work on last week?")
    text = _contents(ctx)
    assert "gearbox clutch" in text and "kanka" in text
    assert "Jabberwocky" not in text          # Andy's web session isn't his
    assert "with this same person" in text


def test_his_past_by_topic(mem):
    tc.set_speaker("web_0e000001", {"operator": True, "id": "session:web_0e000001", "who": "Azrael"})
    text = _contents(kr.recall_conversation("web_0e000001", "What did we talk about regarding the gearbox clutch?"))
    assert "gearbox clutch" in text


def test_a_claimed_name_gets_nothing(mem):
    """Someone in a Discord DM calling themselves Azrael is not him."""
    tc.set_speaker("discord_dm_111111111111111111", {"id": "discord:111111111111111111", "who": "someone calling themselves Azrael"})
    text = _contents(kr.recall_conversation("discord_dm_111111111111111111", "What did we work on last week?"))
    assert "gearbox" not in text and "kanka" not in text


def test_no_speaker_means_this_conversation_only(mem):
    text = _contents(kr.recall_conversation("web_0e000002", "What did we work on last week?"))
    assert text == ""


def test_a_discord_user_gets_their_own_dms(mem):
    mem.record_exchange("discord_dm_222222222222222222", "Help me plan the heist", "Sure.", ts="2026-11-20T01:00:00+00:00")
    tc.set_speaker("discord_channel_9", {"id": "discord:222222222222222222", "who": "Nick"})
    text = _contents(kr.recall_conversation("discord_channel_9", "What did we do before?"))
    assert "heist" in text and "gearbox" not in text


@pytest.mark.parametrize("q,want", [
    ("What did you and I work on together last week?", True),
    ("What have we been working on lately?", True),
    ("Tell me about the Dungeons and Dragons campaign we've been working on.", True),
    ("What should we work on today?", False),
    ("Can we build a birdhouse?", False),
    ("What did you do last night?", False),
])
def test_work_done_together_is_recalled(q, want):
    from gaia_core.cognition.nlu.intent_detection import is_conversation_recall
    assert is_conversation_recall(q) is want


@pytest.mark.parametrize("q,day", [
    ("What did we talk about on November 23rd?", "11-23"),
    ("Remember the 4th of Nov?", "11-04"),
    ("What did we talk about in November?", ""),
])
def test_named_day(q, day):
    assert kr._named_day(q) == day


def test_a_named_day_brings_that_days_exchanges(mem):
    mem.record_exchange(f"discord_dm_{OP}", "Name the new cat Biscuit", "Biscuit it is.",
                        ts="2026-11-24T02:00:00+00:00")   # Nov 23 evening, Pacific
    tc.set_speaker("web_0e000001", {"operator": True, "id": "session:web_0e000001", "who": "Azrael"})
    text = _contents(kr.recall_conversation("web_0e000001", "What did we talk about on November 23rd?"))
    assert "Biscuit" in text and "gearbox" not in text
    assert _contents(kr.recall_conversation("web_0e000001", "What did we talk about on November 2nd?")) == ""


def test_an_empty_named_day_is_said_as_that_day():
    from types import SimpleNamespace

    from gaia_core.utils.prompt_builder import conversation_recall_text
    df = SimpleNamespace(key="web_grounding", value={"q": {
        "results": [], "conversation": True, "topic": "November", "on_record": 0, "day": "11-27"}})
    text = conversation_recall_text(SimpleNamespace(content=SimpleNamespace(data_fields=[df])))
    assert text == "Nothing on record from November 27."


def test_on_record_counts_their_other_conversations(mem):
    from gaia_core.cognition.agent_core import _conversation_count
    tc.set_speaker("web_0e000001", {"operator": True, "id": "session:web_0e000001", "who": "Azrael"})
    assert _conversation_count("web_0e000001") == 2      # his DM + his other web session
