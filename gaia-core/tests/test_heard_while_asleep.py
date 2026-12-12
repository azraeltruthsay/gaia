"""hwfs: a channel message heard while she was asleep is kept in that
channel's history under its own author's name, without changing who is
speaking in the turn in hand."""
from gaia_common.utils import people


def test_speaker_override_labels_the_line(tmp_path, monkeypatch):
    from gaia_core.memory.session_manager import SessionManager
    sm = SessionManager.__new__(SessionManager)
    added = {}

    class _S:
        history = []
    monkeypatch.setattr(sm, "get_or_create_session", lambda sid: added.setdefault(sid, _S()), raising=False)
    monkeypatch.setattr(sm, "_update_markdown_log", lambda *a, **k: None, raising=False)
    monkeypatch.setitem(people._speaking, "discord_channel_9", "Robin")
    try:
        sm.add_message("discord_channel_9", "user", "my idea: pillow forts", meta={"heard": "asleep"},
                       speaker="Casey")
    except Exception:
        pass  # later bookkeeping needs a full manager; the line is already kept
    line = added["discord_channel_9"].history[0]
    assert line["content"] == "Casey: my idea: pillow forts"
    assert line["meta"] == {"heard": "asleep"}
    assert people._speaking["discord_channel_9"] == "Robin"


def test_note_channel_author_can_leave_the_speaker_alone(monkeypatch):
    person = {"id": "p1", "name": {"first": "Casey"}, "accounts": [{"kind": "discord", "id": "77"}]}

    class _Reg:
        def everyone(self):
            return [person]
    monkeypatch.setattr(people, "_alias", lambda reg, p, name, src: p)
    monkeypatch.setitem(people._speaking, "discord_channel_9", "Robin")
    got = people.note_channel_author("discord_channel_9", "77", "", _Reg(), speaking=False)
    assert got is person
    assert people._speaking["discord_channel_9"] == "Robin"
    people.note_channel_author("discord_channel_9", "77", "", _Reg())
    assert people._speaking["discord_channel_9"] == people._main_name(person)
