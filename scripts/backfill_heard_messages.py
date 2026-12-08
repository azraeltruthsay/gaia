#!/usr/bin/env python3
"""Backfill a channel's unanswered messages into her memory (2026-12-08).

Until the fix of the same day, a message in a channel she follows was kept in
her conversation memory only if she answered it, and her session index was
wiped every 20 messages. The markdown chat log (/logs/chat_history) has every
message; this adds the ones her memory lacks, as heard, and with --reindex
rebuilds the session index from her whole conversation memory.

Run in gaia-core (it has the embedding model). Dry run by default:
    docker exec gaia-core python /gaia/GAIA_Project/scripts/backfill_heard_messages.py <session_id> [--apply] [--reindex]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def unanswered(msgs: list) -> list:
    """User messages not directly followed by her reply."""
    return [(ts, text) for i, (role, ts, text) in enumerate(msgs)
            if role == "user" and not (i + 1 < len(msgs) and msgs[i + 1][0] == "assistant")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--log-dir", default="/logs/chat_history")
    a = ap.parse_args()

    from gaia_common.utils.conversation_memory import HEARD_REPLY, ConversationMemory, _clean
    memory = ConversationMemory()
    path = memory._path(a.session_id)
    have = {_clean(r.get("user") or "") for r in memory._read(path)}
    from gaia_core.memory.chat_log import blocks
    msgs = list(blocks((Path(a.log_dir) / f"{a.session_id}.md").read_text(encoding="utf-8")))
    missing = [(ts, t) for ts, t in unanswered(msgs) if _clean(t) not in have]
    print(f"{len(msgs)} messages in the log; {len(have)} exchanges in her memory; "
          f"{len(missing)} unanswered messages missing from it")
    if not a.apply:
        print("dry run; --apply to add them as heard")
        return 0
    added = sum(memory.record_exchange(a.session_id, t, HEARD_REPLY, ts=ts, source="backfill")
                for ts, t in missing)
    print(f"added {added}")
    if a.reindex:
        from gaia_core.memory.session_history_indexer import SessionHistoryIndexer
        ix = SessionHistoryIndexer(a.session_id)
        ix.turns.clear()
        ix.turn_embeddings.clear()
        ix.topics.clear()
        ix.topic_embeddings.clear()
        ix._last_topic_turn_idx = -1
        records = sorted(memory._read(path), key=lambda r: r.get("ts") or "")
        for i, r in enumerate(records):
            ix.index_turn(i, r.get("user") or "", r.get("reply") or "")
            if ix.turns and r.get("ts"):
                ix.turns[-1]["timestamp"] = r["ts"]
        ix._save()
        print(f"session index rebuilt: {len(ix.turns)} exchanges, {len(ix.topics)} topics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
