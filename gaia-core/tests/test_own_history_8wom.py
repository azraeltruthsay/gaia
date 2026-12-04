"""8wom.5: her own past is answered from the primer."""
import pytest

from gaia_core.cognition import knowledge_router as kr
from gaia_core.cognition.nlu.intent_detection import is_conversation_recall, is_own_history
from gaia_core.memory import primer

PRIMER = """# Your History

## The people
Azrael builds you.

## October
You moved to the 12B Core.

## November
You were given the Kanka site for Sunrise in the Valley.

## December
The memory triage.
"""


@pytest.mark.parametrize("q,want", [
    ("What happened with you back in October?", True),
    ("What big changes have happened to you in the last couple of months?", True),
    ("Have you been working on any projects of your own lately?", True),
    ("Tell me about your history.", True),
    ("What did you and I work on together last week?", False),
    ("What happened in the news today?", False),
    ("Have you been to Paris?", False),
])
def test_own_history_intent(q, want):
    assert is_own_history(q) is want


def test_the_two_are_apart():
    assert not is_conversation_recall("What happened with you back in October?")


@pytest.fixture
def with_primer(tmp_path, monkeypatch):
    p = tmp_path / "gaia_primer.md"
    p.write_text(PRIMER)
    monkeypatch.setattr(primer, "PRIMER_PATH", str(p))


def test_a_month_gets_its_section(with_primer):
    ctx = kr.recall_own_history("What happened with you back in October?")
    assert len(ctx.results) == 1 and "12B Core" in ctx.results[0].content
    assert ctx.results[0].trust_tier == "own_record"


def test_lately_gets_the_latest_months(with_primer):
    text = " ".join(r.content for r in kr.recall_own_history(
        "Have you been working on any projects of your own lately?").results)
    assert "Kanka" in text and "triage" in text and "12B" not in text


def test_no_primer_no_results(tmp_path, monkeypatch):
    monkeypatch.setattr(primer, "PRIMER_PATH", str(tmp_path / "none.md"))
    assert kr.recall_own_history("What happened with you in October?").results == []


def test_a_history_section_reaches_the_prompt_whole():
    """8wom.7: cut to 200 characters, a month was its first sentence and Core
    filled the rest with projects she never had."""
    from gaia_common.protocols.cognition_packet import CognitionPacket, Content, DataField, Intent
    from gaia_core.utils.prompt_builder import HISTORY_HEADER, build_from_packet
    q = "Have you been working on any projects of your own lately?"
    section = "From your history (November\n" + "You spent the month on recall. " * 12 + "LAST LINE OF THE MONTH.)"
    pkt = CognitionPacket(content=Content(original_prompt=q), intent=Intent(user_intent="chat"))
    pkt.content.data_fields.append(DataField(key="web_grounding", type="json", source="knowledge_router", value={
        q[:50]: {"source": "knowledge_router:history", "results": [
            {"title": "your history: november", "snippet": section, "url": "", "history": True,
             "trust": "own_record"}]}}))
    text = "\n".join(m["content"] for m in build_from_packet(pkt))
    assert HISTORY_HEADER in text and "LAST LINE OF THE MONTH." in text
