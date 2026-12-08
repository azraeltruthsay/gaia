"""Read the markdown chat log session_manager keeps of every message
(LOGS_DIR/chat_history/<session_id>.md): the only record that holds each
message as it arrives, answered or not."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Tuple

_HEAD = re.compile(r"^### (USER|ASSISTANT) \((\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC\)\s*$")


def log_path(session_id: str) -> Path:
    return Path(os.environ.get("LOGS_DIR", "/logs")) / "chat_history" / f"{session_id}.md"


def blocks(md: str) -> Iterator[Tuple[str, str, str]]:
    """(role, iso timestamp, text) for each message in a chat log."""
    role = ts = None
    lines: List[str] = []
    for line in md.splitlines():
        m = _HEAD.match(line)
        if m or line.strip() == "---":
            if role and "".join(lines).strip():
                yield role, ts, "\n".join(lines).strip()
            role = ts = None
            lines = []
            if m:
                role = m.group(1).lower()
                ts = datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).isoformat()
            continue
        if role:
            lines.append(line)
    if role and "".join(lines).strip():
        yield role, ts, "\n".join(lines).strip()


def messages(session_id: str) -> List[Tuple[str, str, str]]:
    try:
        return list(blocks(log_path(session_id).read_text(encoding="utf-8")))
    except OSError:
        return []
