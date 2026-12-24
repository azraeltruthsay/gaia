"""Authenticator codes are not kept: not in logs, not in her history.

Stdlib only, so every service can import it (gaia-web has no pyotp).
"""
import re

APPROVAL_CODE_RE = re.compile(r"\A\s*\d{6}\s*[.!]?\s*\Z")
REDACTED_CODE = "[approval code]"


def redact_approval_code(text):
    """A message that is an authenticator code, as logs and history keep it."""
    if isinstance(text, str) and APPROVAL_CODE_RE.match(text):
        return REDACTED_CODE
    return text
