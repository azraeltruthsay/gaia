"""An example holds someone's question word for word: only they see it (ihjw)."""
from gaia_common.utils import selector_examples as se


def test_shown_to_the_asker_only():
    row = {"question": "Who is the chief in our story?", "who": "discord:190000000000000101"}
    assert se.shown_to(row, "discord:190000000000000101")
    assert not se.shown_to(row, "discord:190000000000000102")
    assert not se.shown_to(row, "operator", operator=True)


def test_rows_with_no_asker_are_the_operators():
    row = {"question": "What did the harbour chief say?"}
    assert se.shown_to(row, "operator", operator=True)
    assert not se.shown_to(row, "discord:190000000000000102")
    assert not se.shown_to(row, "")


def test_add_records_who_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("SELECTOR_EXAMPLES", str(tmp_path / "e.jsonl"))
    assert se.add("What year did the wall fall?", "web(action=search, query=wall fell year)", "turn",
                  who="discord:190000000000000103")
    assert se.read()[-1]["who"] == "discord:190000000000000103"
