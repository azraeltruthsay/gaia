#!/usr/bin/env python3
"""Enroll a new TOTP secret for GAIA's own approval gate (GAIA_Project-96xm).

Replaces ApprovalStore's reversed-challenge-string confirmation with real
TOTP -- the human approving a sensitive GAIA action now replies with their
authenticator app's current code instead of a server-generated string
reversed by hand (the old method had no real security: anyone who could
read the approval channel could also reverse a 5-letter string).

Run once, on the host, before (re)starting gaia-mcp with the
TOTP-gated ApprovalStore. Writes the secret to the Docker-secret source
file docker-compose.yml's `gaia_mcp_totp_secret` entry points at
(`${GAIA_SECRETS_DIR:-$HOME/.gaia/secrets}/gaia_mcp_totp_secret`) and
prints the provisioning URI to scan into an authenticator app.

`--candidate` enrolls gaia-mcp-candidate's own secret instead
(`gaia_mcp_candidate_totp_secret`, docker-compose.candidate.yml), so the
candidate never holds production's.

This is a SEPARATE, independent secret from gaia-ops-broker's own TOTP
enrollment -- that one gates Claude Code's host privilege, a different
actor and a different blast radius; this one gates GAIA's own sensitive
tool calls (gaia-mcp's ApprovalStore; gaia-core no longer reads it, ccqf). Per-host project
decision: keep them decoupled rather than share one authenticator entry.

Stdlib only -- deliberately no pyotp/gaia_common dependency, since this
runs on the host before any container exists to provide them (same
reasoning as gaia-doctor's stdlib-only design).
"""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path
from urllib.parse import quote

NAME = "gaia-mcp"
ISSUER = "GAIA MCP Approval"
SECRET_FILENAME = "gaia_mcp_totp_secret"
CANDIDATE_SECRET_FILENAME = "gaia_mcp_candidate_totp_secret"

_BASE32_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"


def random_base32_secret(length: int = 32) -> str:
    """A cryptographically random base32 secret, pyotp-compatible (it
    pads before decoding, so any length of valid base32 characters works)."""
    return "".join(secrets.choice(_BASE32_ALPHABET) for _ in range(length))


def provisioning_uri(secret: str, name: str, issuer: str) -> str:
    label = quote(f"{issuer}:{name}")
    return f"otpauth://totp/{label}?secret={secret}&issuer={quote(issuer)}"


def main() -> int:
    candidate = "--candidate" in sys.argv[1:]
    secrets_dir = Path(os.environ.get("GAIA_SECRETS_DIR", str(Path.home() / ".gaia" / "secrets")))
    target = secrets_dir / (CANDIDATE_SECRET_FILENAME if candidate else SECRET_FILENAME)
    name = f"{NAME}-candidate" if candidate else NAME

    if target.exists():
        reply = input(f"{target} already exists -- overwrite with a new secret? "
                       f"(every container reading it will need to restart) [y/N] ")
        if reply.strip().lower() != "y":
            print("Aborted; existing secret left in place.")
            return 1

    secret = random_base32_secret()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(secret + "\n")
    os.chmod(target, 0o600)

    uri = provisioning_uri(secret, name, ISSUER)
    print(f"Secret written to {target} (mode 600).")
    print()
    print("Scan this into your authenticator app (or add the manual key):")
    print(f"  {uri}")
    print(f"  Manual key: {secret}")
    print()
    if candidate:
        print("Recreate gaia-mcp-candidate to pick it up:")
        print("  docker compose -f docker-compose.candidate.yml up -d --force-recreate gaia-mcp-candidate")
    else:
        print("Recreate gaia-mcp to pick it up:")
        print("  docker compose up -d --force-recreate gaia-mcp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
