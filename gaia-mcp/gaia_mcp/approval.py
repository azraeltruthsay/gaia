"""
Approval Store for MCP sensitive actions.

Manages pending actions that require human approval before execution.
"""

import os
import re
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from gaia_common.utils import get_logger
from gaia_common.utils.totp import load_totp_verifier

logger = get_logger(__name__)

# Limits on approvals. Pure safety: none of them stops a right code from the
# right person in time.
MAX_TTL_S = 900.0                       # a pending action waits 15 minutes at most
LONG_WAIT_S = {"adapter_activate": 86400.0}   # proposed from sleep, approved when he's back
MAX_PENDING = 200                       # live pending actions at once
MAX_FAILS_PER_ACTION = 5                # wrong codes before an action is dropped
GLOBAL_FAIL_BUDGET = 10                 # wrong codes, any action, within the window...
GLOBAL_FAIL_WINDOW_S = 600.0
LOCKOUT_S = 900.0                       # ...lock every approval this long


class ApprovalRefused(PermissionError):
    """Not something that can be approved for who asked; no code is asked for."""
    authority = True


def _who(speaker: Any) -> str:
    if isinstance(speaker, dict):
        return str(speaker.get("who") or speaker.get("id") or "someone")
    return "unknown (no speaker sent)"

# Folders no tool may write into, or read through the shell
_BLOCKED_PATHS = (
    "/etc", "/boot", "/.ssh", "/run/secrets",
    "/authority", "/shared/authority",   # 2nzm.6: the pinned tiers are gaia-mcp's own
    "/proc", "/sys", "/dev", "/root",
    "/sys/fs/cgroup", "/dev/shm", "/var/spool",
)
# 9yd2.1: her continuity (Azrael 2026-12-30): system reference documents, the
# primer, her journals and the conversation records. Her tools never write
# inside them, whatever is approved; they're edited by hand on the host.
_CONTINUITY_PATHS = (
    "/knowledge/system_reference", "/knowledge/primer",
    "/shared/journals", "/knowledge/mempalace/conversations",
)
# Folders a shell command may neither read inside nor name a parent of:
# secrets, process environments, the NotebookLM session, the authority pin.
_SHELL_READ_BLOCKED = ("/run", "/proc", "/auth", "/authority", "/sys")
# Commands that walk the working directory when given no path
_CWD_WALKERS = {"find", "grep", "egrep", "fgrep", "rg", "du", "ls", "tree"}
_INTERPRETER_RE = re.compile(r"^(?:python[0-9.]*|pypy[0-9.]*|node|nodejs|deno|bun|ruby|perl[0-9.]*|php[0-9.]*"
                             r"|lua[0-9.]*|tclsh|wish|bash|sh|dash|zsh|ksh|fish|csh|tcsh|busybox|env)$")


def _inside(path: str, root: str) -> bool:
    """True when path is root or below it (path-component aware)."""
    path = path.rstrip("/") or "/"
    root = root.rstrip("/") or "/"
    if root == "/":
        return True
    return path == root or path.startswith(root + "/")


def _path_candidates(token: str) -> List[str]:
    """The strings in one argument that a program could open as a path."""
    out = [token]
    for sep in ("=", ":", ","):
        if sep in token:
            out.extend(token.split(sep)[1:] if sep == "=" else token.split(sep))
    if token.startswith("-") and "/" in token:
        out.append(token[token.index("/"):])
        # a short flag with its value attached, e.g. -f./x or -Iconf
        if not token.startswith("--") and len(token) > 2:
            out.append(token[2:])
    # a bare flag is not a path
    return [c for c in out if c and not (c.startswith("-") and "/" not in c)]


class ApprovalStore:
    """
    In-memory store for pending actions that require human approval.

    Each pending action is stored as:
        action_id -> {
            "method": str,
            "params": dict,
            "created_at": float,
            "expiry": float,
            "proposal": str,
        }

    The approval workflow (GAIA_Project-96xm):
    1. Action is created (`create_pending`) and queued.
    2. Human reviews the proposal and replies with their current 6-digit
       authenticator (TOTP) code.
    3. `approve` verifies that code against the enrolled secret -- a real
       second factor, unlike the reversed-challenge string this replaced
       (any approval-channel reader could reverse a 5-letter code, so it
       was one factor dressed up as two).
    """

    def __init__(self, ttl_seconds: int = 900):
        """
        Initialize the approval store.

        Args:
            ttl_seconds: Time-to-live for pending actions (default: 15 minutes)
        """
        self._store: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_seconds
        self._fails_recent: List[float] = []
        self._fails_total = 0
        self._dropped_for_fails = 0
        self._locked_until = 0.0
        self._totp_verifier = load_totp_verifier(
            "/run/secrets/gaia_mcp_totp_secret",
            env_var="GAIA_MCP_TOTP_SECRET_FILE",
        )

    def validate_against_blast_shield(self, method: str, params: Dict[str, Any]):
        """
        VouchCore Pattern: Deterministic pre-flight safety check.
        Raises ValueError if action is forbidden regardless of LLM reasoning.

        Hardened v2 (2026-04-09): Uses shlex tokenization and regex word
        boundaries instead of substring matching. Resolves symlinks and
        normalizes paths before checking blocked list.
        """
        if method == "run_shell":
            cmd = str(params.get("command", ""))
            self._validate_shell_command(cmd)

        if method in ("write_file", "ai_write", "replace"):
            # replace names its target file_path; the others name it path
            path = str(params.get("path") or params.get("file_path") or "")
            self._validate_path(path)

        # Also validate paths in shell commands
        if method == "run_shell":
            cmd = str(params.get("command", ""))
            self._validate_shell_paths(cmd)

    def _validate_shell_command(self, cmd: str):
        """Validate shell commands using tokenization, not substring matching."""
        import re

        # Normalize: collapse whitespace, strip
        normalized = " ".join(cmd.split()).lower()

        # Check for command chaining/injection operators
        chain_operators = ["&&", "||", ";", "|", "$(", "`"]
        for op in chain_operators:
            if op in normalized:
                # Split on the operator and validate each part
                parts = re.split(r'[;&|`$()]+', normalized)
                for part in parts:
                    part = part.strip()
                    if part:
                        self._check_forbidden_command(part)
                return

        self._check_forbidden_command(normalized)

    def _check_forbidden_command(self, cmd: str):
        """Check a single (non-chained) command against forbidden patterns."""
        import re

        # Tokenize safely — fall back to split on failure
        try:
            import shlex
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()

        if not tokens:
            return

        base_cmd = tokens[0]
        flags = set(tokens[1:])

        # Destructive file operations (word-boundary matching)
        if base_cmd == "rm" and ({"-rf", "-fr", "-r", "--recursive"} & flags):
            self._block(cmd, "rm with recursive flag")
        if base_cmd in ("rmdir",) and "/" in " ".join(tokens[1:]):
            self._block(cmd, "rmdir on root path")

        # Privilege escalation
        if base_cmd in ("sudo", "su", "doas", "pkexec"):
            self._block(cmd, f"privilege escalation ({base_cmd})")

        # Disk/filesystem destruction
        if base_cmd in ("mkfs", "mkfs.ext4", "mkfs.xfs", "wipefs", "fdisk", "parted"):
            self._block(cmd, f"disk operation ({base_cmd})")
        if base_cmd == "dd" and any("of=/dev/" in t for t in tokens):
            self._block(cmd, "dd to device")

        # Permission escalation
        if base_cmd in ("chmod", "chown", "setfacl"):
            if base_cmd == "chmod" and any(re.match(r'^[0-7]*[4267][0-7]*$', t) for t in tokens[1:]):
                self._block(cmd, "chmod with dangerous permissions (setuid/setgid/world-writable)")
            if base_cmd == "chmod" and ({"+s", "u+s", "g+s", "a+rwx"} & flags):
                self._block(cmd, "chmod setuid/setgid/world-writable")
            if base_cmd == "chown" and "root" in " ".join(tokens[1:]):
                self._block(cmd, "chown to root")

        # Container/namespace escape
        if base_cmd in ("nsenter", "chroot", "unshare", "pivot_root"):
            self._block(cmd, f"container escape ({base_cmd})")

        # Remote code execution
        if base_cmd in ("curl", "wget") and any(p in cmd for p in ["| bash", "|bash", "| sh", "|sh"]):
            self._block(cmd, "remote code execution via pipe")

        # Credential access
        if base_cmd in ("cat", "head", "tail", "less", "more"):
            sensitive_files = ["/etc/shadow", "/etc/passwd", "/run/secrets", "/.ssh/"]
            for sf in sensitive_files:
                if any(sf in t for t in tokens[1:]):
                    self._block(cmd, f"credential access ({sf})")

        # Network listeners
        if base_cmd in ("nc", "ncat", "netcat", "socat") and any(l in flags for l in ["-l", "-lp", "--listen"]):
            self._block(cmd, "network listener")

        # Interpreters: with any argument they run code the allowlist never
        # saw (a script file, -m, combined flags such as -Sc)
        if _INTERPRETER_RE.match(os.path.basename(base_cmd)) and len(tokens) > 1:
            self._block(cmd, f"interpreter with arguments ({base_cmd})")

        # Find with exec
        if base_cmd == "find" and ({"-exec", "-execdir", "-delete", "-ok", "-okdir",
                                     "-fprint", "-fprint0", "-fprintf", "-fls"} & flags):
            self._block(cmd, "find that runs or writes")

    def _validate_path(self, path: str):
        """Validate file paths using normalization and symlink resolution."""
        import os

        if not path:
            return

        # Block relative traversal
        if ".." in path:
            self._block(path, "path traversal (..)")

        # Normalize and resolve symlinks
        try:
            resolved = os.path.realpath(path)
        except (OSError, ValueError):
            resolved = os.path.normpath(path)

        # Also normalize the raw path (without symlink resolution)
        normed = os.path.normpath(path)

        for bp in _BLOCKED_PATHS:
            if _inside(resolved, bp) or _inside(normed, bp):
                logger.critical("BLAST SHIELD: Blocked path (resolved=%s, raw=%s, blocked=%s)", resolved, path, bp)
                raise ValueError(f"Blast Shield: Writing to system/sensitive path '{bp}' is forbidden.")
        for cp in _CONTINUITY_PATHS:
            if _inside(resolved, cp) or _inside(normed, cp):
                logger.critical("BLAST SHIELD: Blocked write to her continuity (resolved=%s, raw=%s)", resolved, path)
                raise ValueError(f"Blast Shield: '{cp}' holds GAIA's continuity; her tools don't write there.")

    def _validate_shell_paths(self, cmd: str, cwd: Optional[str] = None):
        """Check every path a shell command would touch.

        run_shell runs shlex.split(command) with no shell, so the arguments
        checked here are exactly the ones the program receives: quotes and
        escapes are already resolved. Each argument (and any value after
        '=', ':' or ',', or after a short flag) is resolved against the
        working directory the command runs in, then refused when it is
        inside a blocked folder or is a folder that contains one (a
        recursive grep or find of '/' or '/run' reaches /run/secrets).
        """
        import shlex

        try:
            tokens = shlex.split(cmd)
        except ValueError:
            self._block(cmd, "command could not be parsed")
            return
        if not tokens:
            return
        cwd = cwd or os.getcwd()
        base = os.path.basename(tokens[0])
        candidates: List[str] = []
        for tok in tokens[1:]:
            candidates.extend(_path_candidates(tok))
        # with no path argument these walk the working directory
        if base in _CWD_WALKERS:
            candidates.append(".")
        for cand in candidates:
            if not cand:
                continue
            raw = cand if os.path.isabs(cand) else os.path.join(cwd, cand)
            normed = os.path.normpath(raw)
            try:
                resolved = os.path.realpath(raw)
            except (OSError, ValueError):
                resolved = normed
            for p in {normed, resolved}:
                for bp in _BLOCKED_PATHS:
                    if _inside(p, bp):
                        self._block(cmd, f"path inside a protected folder ({bp})")
                for bp in _SHELL_READ_BLOCKED:
                    if _inside(p, bp):
                        self._block(cmd, f"path inside a protected folder ({bp})")
                    if _inside(bp, p):
                        self._block(cmd, f"path contains a protected folder ({p} holds {bp})")

    def _block(self, cmd: str, reason: str):
        """Log and raise for a blocked command."""
        logger.critical("BLAST SHIELD: Blocked command — reason=%s cmd=%s", reason, cmd[:200])
        raise ValueError(f"Blast Shield: {reason}")

    def create_pending(
        self,
        method: str,
        params: Dict[str, Any],
        proposal: Optional[str] = None,
        allow_pending: bool = False,
        ttl_seconds: Optional[float] = None,
    ) -> Tuple[str, float, float]:
        """
        Create a pending action awaiting approval.

        The requester is the call's `_speaker` (kept in params: the approved
        call runs with it). A request from a person other than Azrael can't be
        approved by his code; under MCP_SPEAKER_MODE=enforce it isn't parked.
        """
        # ── 🛡️ BLAST SHIELD CHECK ──
        self.validate_against_blast_shield(method, params)

        from gaia_common.utils.domain_tools import speaker_kind
        from gaia_common.utils.flag_defaults import mcp_speaker_mode
        requester = params.get("_speaker") if isinstance(params, dict) else None
        if speaker_kind(requester) == "person":
            if mcp_speaker_mode() == "enforce":
                raise ApprovalRefused(
                    f"'{method}' needs Azrael's own approval, and this request came from "
                    f"{_who(requester)}; it can't be approved for them.")
            logger.warning("harden-log: would refuse to park '%s' requested by %s (not the operator)",
                           method, _who(requester))

        if ttl_seconds is not None:
            try:
                ttl_req = float(ttl_seconds)
            except (TypeError, ValueError):
                raise ValueError("ttl_seconds must be a number of seconds")
            if ttl_req <= 0:
                raise ValueError("ttl_seconds must be greater than 0")
        else:
            ttl_req = None

        with self._lock:
            now = time.time()
            self._prune(now)
            if len(self._store) >= MAX_PENDING:
                raise ValueError(f"too many actions are waiting for approval ({MAX_PENDING}); "
                                 f"approve or cancel some first")
            action_id = str(uuid.uuid4())
            cap = LONG_WAIT_S.get(method, MAX_TTL_S)
            ttl = min(ttl_req, cap) if ttl_req else min(float(self._ttl), cap)
            expiry = now + ttl

            # Generate proposal if not provided
            if proposal is None:
                try:
                    import json
                    shown = {k: v for k, v in (params or {}).items() if not str(k).startswith("_")}
                    proposal = json.dumps(shown, indent=2, ensure_ascii=False)
                except Exception:
                    proposal = str(params)
            proposal = f"Requested by: {_who(requester)}\n{proposal}"

            self._store[action_id] = {
                "method": method,
                "params": params,
                "created_at": now,
                "expiry": expiry,
                "proposal": proposal,
                "allow_pending": allow_pending,
                "requester": requester if isinstance(requester, dict) else None,
                "fails": 0,
            }

            logger.info(
                f"Created pending action {action_id} method={method} "
                f"expiry={datetime.utcfromtimestamp(expiry).isoformat()}"
            )

            return action_id, now, expiry

    def _prune(self, now: float) -> int:
        """Drop expired actions. Caller holds the lock."""
        expired = [aid for aid, item in self._store.items() if now > item["expiry"]]
        for aid in expired:
            del self._store[aid]
        return len(expired)

    def _note_failure(self, now: float) -> None:
        """A wrong code. Caller holds the lock."""
        self._fails_total += 1
        self._fails_recent = [t for t in self._fails_recent if now - t < GLOBAL_FAIL_WINDOW_S] + [now]
        if len(self._fails_recent) >= GLOBAL_FAIL_BUDGET:
            self._locked_until = now + LOCKOUT_S
            self._fails_recent = []
            logger.critical("Approvals locked for %d min after %d wrong authenticator codes in %d min",
                            int(LOCKOUT_S // 60), GLOBAL_FAIL_BUDGET, int(GLOBAL_FAIL_WINDOW_S // 60))

    def stats(self) -> Dict[str, Any]:
        """For /health: the doctor alarms while approvals are locked."""
        with self._lock:
            now = time.time()
            self._prune(now)
            return {
                "pending": len(self._store),
                "failed_codes_total": self._fails_total,
                "failed_codes_recent": len([t for t in self._fails_recent if now - t < GLOBAL_FAIL_WINDOW_S]),
                "dropped_after_failed_codes": self._dropped_for_fails,
                "locked": now < self._locked_until,
                "locked_until": (datetime.utcfromtimestamp(self._locked_until).isoformat()
                                 if now < self._locked_until else None),
            }

    def list_pending(self) -> List[Dict[str, Any]]:
        """
        List all pending actions.

        Returns:
            List of pending action summaries
        """
        with self._lock:
            now = time.time()
            result = []

            for action_id, item in list(self._store.items()):
                # Skip expired
                if now > item["expiry"]:
                    del self._store[action_id]
                    continue

                # Truncate long proposals
                proposal = item.get("proposal", "")
                if len(proposal) > 2000:
                    proposal = proposal[:2000] + "\n... [truncated]"

                result.append({
                    "action_id": action_id,
                    "method": item["method"],
                    "created_at": datetime.utcfromtimestamp(item["created_at"]).isoformat(),
                    "expiry": datetime.utcfromtimestamp(item["expiry"]).isoformat(),
                    "proposal": proposal,
                })

            return result

    def approve(self, action_id: str, totp_code: str, speaker: Any = None) -> Dict[str, Any]:
        """
        Approve a pending action.

        Args:
            action_id: The action ID to approve
            totp_code: The human's current 6-digit authenticator code
            speaker: who sent the code (gaia-core's speaker for that turn);
                under MCP_SPEAKER_MODE=enforce it must be Azrael

        Returns:
            The approved action details

        Raises:
            KeyError: If action not found or expired
            ValueError: If no TOTP secret is enrolled, the code is invalid, the
                action was dropped after too many wrong codes, or approvals
                are locked
            ApprovalRefused: the code didn't come from Azrael (enforce mode)
        """
        from gaia_common.utils.domain_tools import speaker_kind
        from gaia_common.utils.flag_defaults import mcp_speaker_mode
        with self._lock:
            now = time.time()
            self._prune(now)
            if now < self._locked_until:
                mins = max(1, int((self._locked_until - now) // 60) + 1)
                raise ValueError(f"approvals are locked for about {mins} min after repeated wrong codes")

            item = self._store.get(action_id)
            if not item:
                raise KeyError("action_id not found or expired")

            if speaker_kind(speaker) != "operator":
                if mcp_speaker_mode() == "enforce":
                    raise ApprovalRefused(
                        f"Only Azrael can approve this; the code came from {_who(speaker)}.")
                logger.warning("harden-log: would refuse approval of %s ('%s', requested by %s) "
                               "sent by %s (not the operator)", action_id, item["method"],
                               _who(item.get("requester")), _who(speaker))

            # Fail closed: no enrolled secret means nothing can be approved,
            # not that approval is skipped.
            if not self._totp_verifier or not self._totp_verifier.verify(totp_code):
                self._note_failure(now)
                item["fails"] = item.get("fails", 0) + 1
                if item["fails"] >= MAX_FAILS_PER_ACTION:
                    del self._store[action_id]
                    self._dropped_for_fails += 1
                    logger.warning("Dropped pending action %s after %d wrong codes", action_id,
                                   MAX_FAILS_PER_ACTION)
                    raise ValueError(f"invalid or expired authenticator code; after "
                                     f"{MAX_FAILS_PER_ACTION} wrong codes the action was dropped, "
                                     f"ask for it again")
                raise ValueError("invalid or expired authenticator code")

            # Remove from pending
            payload = {
                "method": item["method"],
                "params": item["params"],
                "created_at": item["created_at"],
            }
            del self._store[action_id]

            logger.info(f"Approved action {action_id} method={item['method']}")
            return payload

    def cancel(self, action_id: str) -> bool:
        """
        Cancel a pending action.

        Args:
            action_id: The action ID to cancel

        Returns:
            True if cancelled, False if not found
        """
        with self._lock:
            if action_id in self._store:
                del self._store[action_id]
                logger.info(f"Cancelled action {action_id}")
                return True
            return False

    def cleanup_expired(self) -> int:
        """
        Remove all expired actions.

        Returns:
            Number of expired actions removed
        """
        with self._lock:
            n = self._prune(time.time())
            if n:
                logger.info(f"Cleaned up {n} expired actions")
            return n
