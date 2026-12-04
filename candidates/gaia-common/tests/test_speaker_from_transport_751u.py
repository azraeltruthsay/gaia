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
