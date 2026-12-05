"""751u: who she's speaking with comes from the transport too, not only the session id."""
from gaia_common.utils.people import PeopleRegistry, speaker_line


def _reg(tmp_path):
    r = PeopleRegistry(root=tmp_path)
    r.create("Azrael", accounts=[{"kind": "discord", "id": "111"}], relationship="your creator")
    r.create("Robin", accounts=[{"kind": "discord", "id": "222"}])
    return r


def test_operator_on_the_web_is_azrael(tmp_path):
    line = speaker_line("web-abc", _reg(tmp_path), teller={"operator": True, "id": "session:web-abc"})
    assert line.startswith("You are speaking with Azrael")


def test_a_discord_id_finds_its_person(tmp_path):
    line = speaker_line("probe-x", _reg(tmp_path), teller={"id": "discord:222"})
    assert line.startswith("You are speaking with Robin")


def test_a_stranger_is_unknown_not_azrael(tmp_path):
    line = speaker_line("probe-y", _reg(tmp_path), teller={"id": "discord:999", "who": "Discord user 999"})
    assert line.startswith("You don't know who you're speaking with")


def test_no_teller_and_unrecorded_is_nobody(tmp_path):
    assert speaker_line("simon-20261204-x", _reg(tmp_path)) == ""


def test_a_stranger_hears_only_that_she_knows_them(tmp_path):
    from gaia_common.utils.people import mentioned_line
    r = _reg(tmp_path)
    robin = r.find_by_name("Robin")[0]
    r.add_fact(robin["id"], "Robin is a licensed engineer", told_by="Azrael")
    r.add_fact(robin["id"], "Robin plays the cello", told_by="Robin", share=True)
    line = mentioned_line("Who's Robin?", "probe-z", r, teller={"id": "discord:999"})
    assert "someone you know" in line and "engineer" not in line and "cello" in line
    full = mentioned_line("Who's Robin?", "probe-z", r, teller={"id": "discord:111", "operator": True})
    assert "engineer" in full


def test_palace_keeps_a_told_fact_about_someone_from_a_stranger(tmp_path, monkeypatch):
    from gaia_common.utils import mempalace, people
    monkeypatch.setattr(people, "default_root", lambda: tmp_path / "people")
    reg = people.PeopleRegistry(root=tmp_path / "people")
    reg.create("Robin", accounts=[{"kind": "discord", "id": "22222222222222222"}])
    hit = {"snippet": "Robin is a licensed engineer", "told_by": [{"id": "discord:11111111111111111"}]}
    assert mempalace._names_someone_else(hit, "discord:99999999999999999")
    assert not mempalace._names_someone_else(hit, "discord:11111111111111111")      # who told it
    assert not mempalace._names_someone_else(hit, "discord:22222222222222222")      # Robin herself
    assert not mempalace._names_someone_else({"snippet": "Rainier is 14,410 ft", "told_by": [{"id": "x"}]}, "")


def test_who_else_names_and_topics_for_azrael_only(tmp_path):
    from gaia_common.utils.conversation_memory import ConversationMemory
    from gaia_common.utils.people import is_who_else, who_else_line
    r = _reg(tmp_path)
    r.create("Sam", accounts=[{"kind": "session", "id": "web_1234abcd"}])
    mem = ConversationMemory(tmp_path / "conversations")
    mem.record_exchange("web_1234abcd", "Can you explain bridge trusses and steel loads?", "Sure.")
    mem.record_exchange("web_5678abcd", "my own dashboard chat about gears", "ok")   # Azrael's
    asked = "Who else have you been talking with lately?"
    assert is_who_else(asked) and not is_who_else("Who are you?")
    line = who_else_line(asked, "discord_dm_11111111111111111", {"operator": True}, registry=r, memory=mem)
    assert "Sam" in line and "steel" in line and "gears" not in line
    assert "Can you explain" not in line                                 # no quotes
    other = who_else_line(asked, "discord_dm_99999999999999999", {"id": "discord:9"}, registry=r, memory=mem)
    assert "Sam" not in other and "private" in other


def test_a_question_about_someone_she_knows_is_the_people_wings(tmp_path):
    from gaia_common.utils.people import asks_about_known_person, people_answer
    r = _reg(tmp_path)
    assert asks_about_known_person("Who's Robin?", r)
    assert asks_about_known_person("what do you know about robin", r)
    assert not asks_about_known_person("Who's Robin Williams?", r)
    assert not asks_about_known_person("Who is the mayor?", r)
    assert not asks_about_known_person("What do you know about me?", r)
    assert people_answer("Has anyone else been talking to you?", r)
