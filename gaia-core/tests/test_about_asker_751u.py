"""751u: a question about the asker is answered from who is speaking."""
from gaia_core.cognition.nlu.intent_detection import is_about_asker


def test_questions_about_the_asker():
    for q in ["Who am I?", "Do you know who I am?", "What do you know about me?",
              "Do you remember me?", "What's my name?", "Have we talked before?"]:
        assert is_about_asker(q), q


def test_not_about_the_asker():
    for q in ["Who's Andy?", "What do you know about Mount Rainier?", "Who am I kidding, it's late",
              "Tell me about yourself"]:
        assert not is_about_asker(q), q


def test_a_pronoun_is_not_research():
    from gaia_core.cognition.research_router import detect_research_intent
    assert detect_research_intent("What do you know about me?") is None
    assert detect_research_intent("What do you know about yourself?") is None
    assert detect_research_intent("What do you know about Mount Rainier?") == "Mount Rainier"


def test_who_else_from_a_stranger_is_answered_with_no_names():
    from types import SimpleNamespace
    from gaia_core.models import turn_context
    from gaia_core.utils import prompt_builder as pb
    pkt = SimpleNamespace(content=SimpleNamespace(original_prompt="Who else have you been talking with lately?"),
                          header=SimpleNamespace(session_id="discord_dm_99999999999999999"))
    turn_context.set_speaker("discord_dm_99999999999999999", {"id": "discord:99999999999999999"})
    try:
        assert pb.who_else_private_text(pkt) == pb.WHO_ELSE_PRIVATE
        turn_context.set_speaker("discord_dm_99999999999999999", {"id": "discord:1", "operator": True})
        assert pb.who_else_private_text(pkt) is None
    finally:
        turn_context._speakers.pop("discord_dm_99999999999999999", None)


def test_what_do_you_know_about_me_answers_from_her_record(tmp_path, monkeypatch):
    """zal8: Azrael's people record is empty; Prime told him "I have no cached
    data on you". He gets his part of her history; a known person their record."""
    from types import SimpleNamespace
    from gaia_common.utils import people
    from gaia_core.memory import primer
    from gaia_core.models import turn_context
    from gaia_core.utils import prompt_builder as pb
    monkeypatch.setattr(people, "default_root", lambda: tmp_path / "people")
    reg = people.PeopleRegistry(root=tmp_path / "people")
    reg.create("Azrael", accounts=[{"kind": "discord", "id": "11111111111111111"}], relationship="who created you")
    sam = reg.create("Sam", accounts=[{"kind": "discord", "id": "22222222222222222"}])
    reg.add_fact(sam["id"], "Sam keeps bees", told_by="Sam")
    (tmp_path / "primer.md").write_text("# Your History\n\n## The people\n\n- **Azrael** built you.\n- **Sam** keeps bees.\n\n"
                                        "## November\n\nOld things.\n\n## December\n\n- December 1: new things.\n")
    monkeypatch.setattr(primer, "PRIMER_PATH", str(tmp_path / "primer.md"))
    pkt = lambda sid: SimpleNamespace(content=SimpleNamespace(original_prompt="What do you know about me?"),  # noqa: E731
                                      header=SimpleNamespace(session_id=sid))
    try:
        turn_context.set_speaker("s-az", {"id": "discord:11111111111111111", "operator": True})
        az = pb.about_asker_text(pkt("s-az"))
        assert "Azrael built you" in az and "new things" in az and "Old things" not in az
        turn_context.set_speaker("s-sam", {"id": "discord:22222222222222222"})
        mine = pb.about_asker_text(pkt("s-sam"))
        assert "keeps bees" in mine and "Azrael built you" not in mine
        turn_context.set_speaker("s-x", {"id": "discord:99999999999999999"})
        assert pb.about_asker_text(pkt("s-x")) is None
    finally:
        for s in ("s-az", "s-sam", "s-x"):
            turn_context._speakers.pop(s, None)
