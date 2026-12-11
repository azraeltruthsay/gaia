"""#gamedev 2026-12-08: in a channel she follows, messages she didn't answer
were never kept, and the session index was wiped every 20 messages."""
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from gaia_core.memory import session_manager as sm_mod
from gaia_core.memory.session_history_indexer import SessionHistoryIndexer

SID = "discord_channel_100000000000000123"


class _Embed:
    def encode(self, texts, show_progress_bar=False):
        out = []
        for t in texts:
            v = np.zeros(32, dtype=np.float32)
            for i, ch in enumerate(t[:64]):
                v[i % 32] += ord(ch) / 128.0
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)


@pytest.fixture
def sm(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPAL_PALACE_PATH", str(tmp_path / "palace"))
    SessionHistoryIndexer._instances.clear()
    ix = SessionHistoryIndexer(SID, persist_dir=str(tmp_path / "sv"))
    ix._model, ix._model_checked = _Embed(), True
    SessionHistoryIndexer._instances[SID] = ix
    cfg = MagicMock()
    cfg.SHARED_DIR = str(tmp_path)
    cfg.KNOWLEDGE_CODEX_DIR = str(tmp_path / "k")
    m = sm_mod.SessionManager(cfg)
    m.max_active_messages = 999
    monkeypatch.setattr(m, "_save_state", lambda: None)
    m.summarizer.generate_summary = MagicMock(return_value="s")
    m.keyword_extractor.extract_keywords = MagicMock(return_value=[])
    m.archiver.archive_conversation = MagicMock()
    with patch("gaia_core.memory.session_history_indexer._get_embed_model", return_value=_Embed()):
        yield m, ix, tmp_path / "palace" / "conversations"
    SessionHistoryIndexer._instances.clear()


def _records(root):
    f = next(root.glob("*.jsonl"))
    return [json.loads(x) for x in f.read_text().splitlines()]


def test_since_last_reply():
    h = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "r"},
         {"role": "user", "content": "b"}, {"role": "user", "content": "t", "meta": {"tool": "web"}},
         {"role": "user", "content": "c"}]
    assert [t["content"] for t in sm_mod._since_last_reply(h)] == ["b", "c"]


def test_reply_keeps_everything_said_since_her_last(sm):
    m, ix, root = sm
    for text in ("first idea", "second idea", "a question for her"):
        m.add_message(SID, "user", text)
    m.add_message(SID, "assistant", "my answer")
    from gaia_common.utils.conversation_memory import HEARD_REPLY
    rec = _records(root)
    assert [(r["user"], r["reply"]) for r in rec] == [
        ("first idea", HEARD_REPLY), ("second idea", HEARD_REPLY), ("a question for her", "my answer")]
    assert [t["user"] for t in ix.turns] == ["first idea", "second idea", "a question for her"]


def test_unanswered_messages_cut_by_the_trim_are_kept_as_heard(sm):
    from gaia_common.utils.conversation_memory import HEARD_REPLY
    m, ix, root = sm
    m.add_message(SID, "user", "hello")
    m.add_message(SID, "assistant", "hi")
    for i in range(12):
        m.add_message(SID, "user", f"idea number {i}")
    m.keep_after_archive = 4
    m.summarize_and_archive(SID)
    heard = [r["user"] for r in _records(root) if r["reply"] == HEARD_REPLY]
    assert heard == [f"idea number {i}" for i in range(8)]   # 8..11 are still live
    assert len(m.get_or_create_session(SID).history) == 4
    m.add_message(SID, "assistant", "reply")                 # carries 8..11 into memory
    users = [r["user"] for r in _records(root)]
    assert users[-4:] == [f"idea number {i}" for i in range(8, 12)]
    assert len(ix.turns) == 13                               # nothing wiped


def test_index_dedupes_by_text_and_caps(sm, monkeypatch):
    _, ix, _ = sm
    ix.index_turn(0, "u", "a")
    ix.index_turn(0, "u2", "a2")      # same position after a trim: still kept
    ix.index_turn(5, "u", "a")        # same text: not kept twice
    assert [t["user"] for t in ix.turns] == ["u", "u2"]
    monkeypatch.setattr(SessionHistoryIndexer, "MAX_TURNS", 3)
    for i in range(5):
        ix.index_turn(i, f"x{i}", "y")
    assert len(ix.turns) == 3 == len(ix.turn_embeddings) and ix.turns[-1]["user"] == "x4"


def test_a_heard_message_is_kept_once(sm):
    """2026-12-11: kept when she replied and again when trimmed: 15 doubles."""
    m, ix, root = sm
    turns = [{"role": "user", "content": "Robin: or chain of action", "timestamp": "2026-12-11T19:56:14+00:00"},
             {"role": "user", "content": "Casey: map the story", "timestamp": "2026-12-11T19:57:36+00:00"}]
    assert m._keep_heard(SID, turns) == 2
    assert m._keep_heard(SID, turns) == 0
    assert len(_records(root)) == 2
