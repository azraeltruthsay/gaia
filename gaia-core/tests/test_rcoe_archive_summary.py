"""rcoe: each archive kept, and the summary is a summary."""
import json
from types import SimpleNamespace

from gaia_core.memory.conversation import summarizer as S
from gaia_core.memory.conversation.archiver import ConversationArchiver


def test_archives_do_not_overwrite(tmp_path, monkeypatch):
    a = ConversationArchiver(SimpleNamespace(HISTORY_DIR=str(tmp_path)))
    import gaia_core.memory.conversation.archiver as mod
    times = iter(["20261208T200000", "20261208T210000"])

    class _DT:
        @staticmethod
        def now(tz=None):
            return SimpleNamespace(strftime=lambda f: next(times), isoformat=lambda: "t")
    monkeypatch.setattr(mod, "datetime", _DT)
    a.archive_conversation("s1", "default", [{"role": "user", "content": "one"}], "", [])
    a.archive_conversation("s1", "default", [{"role": "user", "content": "two"}], "", [])
    files = sorted((tmp_path / "conversations" / "default").glob("s1_*.json"))
    assert len(files) == 2 and json.loads(files[0].read_text())["messages"][0]["content"] == "one"


def test_summary_prompt_marks_the_conversation_off():
    p = S.summary_prompt("User: what if the forest is the player?\nAssistant: Interesting.")
    assert p.startswith("<conversation>\n") and p.index("</conversation>") < p.index("Summarize")
    assert "don't answer" in S.SUMMARY_SYSTEM


def test_generate_summary_sends_system_then_prompt(monkeypatch):
    seen = {}

    class LLM:
        def create_chat_completion(self, messages, max_tokens):
            seen["messages"] = messages
            return {"choices": [{"message": {"content": "They discussed a forest game."}}]}
    out = S.ConversationSummarizer(llm=LLM()).generate_summary(
        [{"role": "user", "content": "Sam: what if you ARE the forest?"}])
    assert seen["messages"][0] == {"role": "system", "content": S.SUMMARY_SYSTEM}
    assert seen["messages"][1]["content"].startswith("<conversation>")
    assert "forest" in out
