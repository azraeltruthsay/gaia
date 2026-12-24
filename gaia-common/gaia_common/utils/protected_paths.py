"""Files that never self-deploy: a change to one goes to the architect queue.

Matched by repo path (with or without the ``candidates/`` prefix), not by
basename, so ``gaia_mcp/server.py`` is protected and an unrelated
``server.py`` elsewhere is not. CodeMind (``is_vital_organ``) and the
doctor (before any promote) both check this list; the doctor is stdlib-only
and keeps its own copy, ``PROTECTED_REPO_PATHS`` in doctor.py, which a test
holds in step with this one.
"""

from __future__ import annotations

import fnmatch
from pathlib import PurePosixPath
from typing import Iterable, List, Optional

# Repo-relative globs ("*" also matches "/").
PROTECTED_REPO_PATHS: tuple = (
    # authority, auth and privacy
    "gaia-common/gaia_common/utils/service_auth.py",
    "gaia-common/gaia_common/utils/domain_tools.py",
    "gaia-common/gaia_common/utils/totp.py",
    "gaia-common/gaia_common/utils/outbound_privacy.py",
    "gaia-common/gaia_common/utils/untrusted.py",
    "gaia-common/gaia_common/utils/flag_defaults.py",
    "gaia-common/gaia_common/utils/protected_paths.py",
    "gaia-core/gaia_core/cognition/told_facts.py",
    "gaia-core/gaia_core/utils/cli_auth.py",
    "gaia-core/gaia_core/utils/mcp_client.py",
    # the self-modification loop itself
    "gaia-common/gaia_common/utils/codemind_*.py",
    "gaia-core/gaia_core/cognition/sleep_task_scheduler.py",
    # tool server and approvals
    "gaia-mcp/gaia_mcp/approval.py",
    "gaia-mcp/gaia_mcp/authority_pin.py",
    "gaia-mcp/gaia_mcp/server.py",
    "gaia-mcp/gaia_mcp/tools.py",
    "gaia-mcp/gaia_mcp/main.py",
    # the supervisor and the hands
    "gaia-doctor/*",
    "gaia-orchestrator/gaia_orchestrator/main.py",
)

# Matched against the file name wherever it sits.
PROTECTED_NAMES: tuple = (
    "docker-compose*.yml",
    "docker-compose*.yaml",
    "Dockerfile*",
)


def repo_relative(path: str) -> Optional[str]:
    """``/repo/candidates/gaia-mcp/gaia_mcp/x.py`` -> ``gaia-mcp/gaia_mcp/x.py``.

    The part after the last ``candidates`` segment, or else from the first
    ``gaia-*`` segment. None when neither is in the path."""
    parts = [p for p in PurePosixPath(str(path).replace("\\", "/")).parts if p not in ("", "/", ".")]
    if "candidates" in parts:
        idx = len(parts) - 1 - parts[::-1].index("candidates")
        rest = parts[idx + 1:]
        return "/".join(rest) if rest else None
    for i, p in enumerate(parts):
        if p.startswith("gaia-"):
            return "/".join(parts[i:])
    return None


def is_protected(path: str) -> bool:
    """True when a change to this file must go to the architect."""
    if not path:
        return False
    name = PurePosixPath(str(path).replace("\\", "/")).name
    if any(fnmatch.fnmatchcase(name, pat) for pat in PROTECTED_NAMES):
        return True
    rel = repo_relative(path)
    if rel is None:
        return False
    return any(fnmatch.fnmatchcase(rel, pat) for pat in PROTECTED_REPO_PATHS)


def protected_among(paths: Iterable[str]) -> List[str]:
    return [p for p in paths if is_protected(p)]
