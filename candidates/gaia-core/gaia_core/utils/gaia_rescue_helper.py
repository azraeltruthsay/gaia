"""GAIA rescue helper for gaia-core: gaia-common's implementation, with state
reads and writes routed through MCP so her writes are audited.

Until 2026-12-02 (rdq1.6) this was a 711-line second copy of
gaia_common.utils.gaia_rescue_helper: 21 functions identical, 11 drifted
(MCP-first I/O and fragment checks here; local I/O there), and
self_reflection's sketches took the other copy's path. Now there's one
implementation; this module only swaps its I/O. Importing it registers the
subclass, so gaia_common's module-level helpers (sketch, recall_fact, ...)
use MCP in gaia-core too. gaia-mcp, the writer, keeps local I/O.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from gaia_common.utils import gaia_rescue_helper as _base
from gaia_common.utils.gaia_rescue_helper import (  # noqa: F401  (re-exports)
    buffer_and_execute_shell,
    clear_sketchpad,
    code_read,
    code_span,
    code_summarize,
    code_symbol,
    get_recent_facts,
    load_blueprint,
    load_cheatsheet,
    queue_thought_seed,
    recall_fact,
    remember_fact,
    show_sketchpad,
    sketch,
    sketchpad_clear,
    sketchpad_read,
    sketchpad_write,
)

logger = logging.getLogger("GAIA.RescueHelper")


class MCPRescueHelper(_base.GAIARescueHelper):
    """State I/O through MCP (audited); local file I/O when MCP can't."""

    def _read_text(self, path: Path) -> Optional[str]:
        try:
            from gaia_core.utils.mcp_client import ai_read
            r = ai_read(str(path))
            if r.get("ok"):
                return r.get("content") or ""
        except Exception:
            logger.debug("MCP read failed for %s; reading locally", path, exc_info=True)
        return super()._read_text(path)

    def _write_text(self, path: Path, text: str) -> None:
        try:
            from gaia_core.utils.mcp_client import ai_write
            if ai_write(str(path), text).get("ok"):
                return
        except Exception:
            logger.debug("MCP write failed for %s; writing locally", path, exc_info=True)
        super()._write_text(path, text)

    def _run(self, command: str, parts: List[str]) -> tuple:
        try:
            from gaia_core.utils.mcp_client import ai_execute
            r = ai_execute(command, timeout=30, shell=False, dry_run=False)
            if r.get("ok"):
                return r.get("stdout") or "", r.get("stderr") or ""
        except Exception:
            logger.debug("MCP execute failed; running locally", exc_info=True)
        return super()._run(command, parts)

    def _after_shell(self, command: str, result: str) -> None:
        from gaia_core.memory.status_tracker import GAIAStatus
        GAIAStatus.update("last_command_output", result)


GAIARescueHelper = MCPRescueHelper
_base.use_helper_class(MCPRescueHelper)
