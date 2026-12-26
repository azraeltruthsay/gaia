"""j80s: a bare call written as text, <remember(topic="Odile", detail="...")>,
reached the person as written; no parser knew the form."""
from gaia_common.utils.tool_call_parser import ParseEventType, ToolCallParser

CALL = '<remember(topic="Odile\'s Story", detail="A keeper named Odile finds a brass key.")>'


def _run(tokens):
    p = ToolCallParser()
    events = []
    for t in tokens:
        events += p.feed(t)
    events += p.flush()
    text = "".join(e.text for e in events if e.type == ParseEventType.TEXT)
    calls = [e for e in events if e.type == ParseEventType.TOOL_CALL_DETECTED]
    return text, calls


def test_a_bare_call_is_a_call_not_text():
    text, calls = _run([CALL + " Done. What's next?"])
    assert "<remember(" not in text and "Done. What's next?" in text
    assert calls[0].tool_name == "remember" and calls[0].tool_params["topic"] == "Odile's Story"


def test_split_across_tokens():
    text, calls = _run(["Sure. <rem", "ember(topic=", '"Odile", detail="key")', "> Done."])
    assert "<rem" not in text and text.strip().startswith("Sure.") and text.strip().endswith("Done.")
    assert calls and calls[0].tool_params == {"topic": "Odile", "detail": "key"}


def test_ordinary_angle_brackets_stay_text():
    text, calls = _run(["Use <b>bold</b>, and 3 < 4 (always). Generics like List<int> too."])
    assert not calls and text == "Use <b>bold</b>, and 3 < 4 (always). Generics like List<int> too."


def test_quoted_in_inline_code_is_shown():
    text, calls = _run(['You could write `<search(query="x")>` to look it up.'])
    assert not calls and '<search(query="x")>' in text


def test_the_tag_form_is_a_call_too():
    """0wmy: '<knowledge>recall(topic=Maddox Quarrel)</knowledge>' (2026-12-25)."""
    text, calls = _run(['<knowledge>recall(topic="Maddox Quarrel")</knowledge> Let me see.'])
    assert "<knowledge>" not in text and "Let me see." in text
    assert (calls[0].tool_name, calls[0].tool_action, calls[0].tool_params) == (
        "knowledge", "recall", {"topic": "Maddox Quarrel"})


def test_the_tag_form_split_across_tokens():
    text, calls = _run(["Sure. <know", "ledge>rec", "all(topic=Maddox)", "</knowledge> Done."])
    assert "<know" not in text and " ".join(text.split()) == "Sure. Done."
    assert calls and calls[0].tool_action == "recall"


def test_ordinary_tags_with_parentheses_stay_text():
    text, calls = _run(["<b>Note</b> (see above), and <i>this</i>."])
    assert not calls and text == "<b>Note</b> (see above), and <i>this</i>."
