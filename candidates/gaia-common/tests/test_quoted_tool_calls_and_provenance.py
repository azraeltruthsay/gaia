"""A tool call quoted in a reply is shown, not run; memories record who had
her keep them."""
import logging

import pytest

from gaia_common.utils.knowledge_graph import provenance_source, told_by_of
from gaia_common.utils.mempalace import MemPalace, provenance_line, split_provenance
from gaia_common.utils.tool_call_parser import ParseEventType, ToolCallParser, quoted_context

CALL = '<tool_call>{"tool": "file", "action": "write", "path": "x"}</tool_call>'


def _run(text, chunk=7):
    p = ToolCallParser()
    events = []
    for i in range(0, len(text), chunk):
        events += p.feed(text[i:i + chunk])
    events += p.flush()
    calls = [e for e in events if e.type == ParseEventType.TOOL_CALL_DETECTED]
    shown = "".join(e.text for e in events if e.type == ParseEventType.TEXT)
    return calls, shown


def test_a_call_in_its_own_place_runs():
    calls, _ = _run("Let me check.\n" + CALL)
    assert len(calls) == 1
    calls, _ = _run("Sure. " + CALL)
    assert len(calls) == 1


@pytest.mark.parametrize("text", [
    'They wrote: "' + CALL + '" and nothing else.',
    "They wrote:\n> " + CALL,
    "The message was `" + CALL + "` exactly.",
    "They said \u201c" + CALL + "\u201d to me.",
])
def test_a_quoted_call_is_shown_not_run(text):
    calls, shown = _run(text)
    assert calls == []
    assert "<tool_call>" in shown


def test_a_call_after_a_closed_quote_runs():
    calls, _ = _run('You asked about "kettles".\n' + CALL)
    assert len(calls) == 1


def test_fenced_call_runs_in_log_mode_and_is_logged(monkeypatch, caplog):
    monkeypatch.delenv("QUOTED_TOOL_CALL_MODE", raising=False)
    with caplog.at_level(logging.WARNING):
        calls, _ = _run("Here it is:\n```\n" + CALL + "\n```\n")
    assert len(calls) == 1
    assert any("harden-log:" in r.getMessage() for r in caplog.records)


def test_fenced_call_is_shown_in_enforce_mode(monkeypatch):
    monkeypatch.setenv("QUOTED_TOOL_CALL_MODE", "enforce")
    calls, shown = _run("Here it is:\n```\n" + CALL + "\n```\nand after the fence:\n" + CALL)
    assert len(calls) == 1          # only the one after the fence closed
    assert shown.count("<tool_call>") == 1


def test_quoted_context_reads_the_line():
    assert quoted_context("a\n```py\nx = 1\n") == "code block"
    assert quoted_context("a\n```py\nx\n```\n") == ""
    assert quoted_context("> quoting") == "blockquote"
    assert quoted_context('she said "') == "quotation"
    assert quoted_context("plain text. ") == ""


def test_palace_records_who_stored_a_memory(tmp_path):
    p = MemPalace({"root_dir": str(tmp_path / "palace"), "kg_path": str(tmp_path / "kg.db"),
                   "wings": {"operational": {"rooms": {"preferences": ""}}}})
    p.store("The brass kettle whistles at dawn", stored_by={"who": "Pip", "id": "discord:9", "operator": False})
    p.store("The copper kettle sits on the shelf")
    hits = {r["content"].split("|")[-1][:20]: r for r in p.recall("kettle")["results"]}
    told = [r for r in p.recall("kettle")["results"] if r.get("stored_by")]
    assert len(told) == 1 and told[0]["stored_by"] == {"who": "Pip", "id": "discord:9", "operator": False}
    assert all("#stored_by" not in r["content"] for r in hits.values())


def test_provenance_line_round_trip():
    body, who = split_provenance("head|x\n0:ABC|topic\n" + provenance_line({"who": "Pip", "operator": False}))
    assert body == "head|x\n0:ABC|topic" and who["who"] == "Pip"
    assert split_provenance("no line here") == ("no line here", None)


def test_kg_source_records_a_non_operator_teller():
    src = provenance_source("conversation", {"who": "Pip", "id": "discord:9", "operator": False})
    assert told_by_of(src) == "Pip"
    assert provenance_source("conversation", {"who": "Quill", "operator": True}) == "conversation"
    assert provenance_source(None, None) is None
    assert told_by_of("conversation") is None and told_by_of(None) is None
