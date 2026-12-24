"""Shared fixtures for gaia-mcp tests."""

import os
import tempfile

# 2nzm.6: importing the server applies the authority pin; tests pin into
# scratch with a scratch key, never the real pin or key. Set, not defaulted:
# inside the live gaia-mcp container (where the doctor runs these tests)
# AUTHORITY_PIN_PATH already names the real pin.
_PIN_DIR = tempfile.mkdtemp(prefix="pin-")
os.environ["AUTHORITY_PIN_PATH"] = os.path.join(_PIN_DIR, "pinned.json")
with open(os.path.join(_PIN_DIR, "key"), "w") as _f:
    _f.write("test-key")
os.environ["GAIA_MCP_PIN_KEY_FILE"] = os.path.join(_PIN_DIR, "key")

import pyotp  # noqa: E402
import pytest  # noqa: E402
from gaia_common.utils.totp import TotpVerifier  # noqa: E402
from gaia_mcp.approval import ApprovalStore  # noqa: E402


@pytest.fixture
def totp_secret() -> str:
    """A known TOTP secret for tests -- never the real enrolled one."""
    return pyotp.random_base32()


@pytest.fixture
def approval_store(totp_secret):
    """A fresh ApprovalStore with a short TTL and a known TOTP secret
    (GAIA_Project-96xm): the real constructor loads the secret from
    /run/secrets, which won't exist in tests, so inject a verifier
    directly rather than relying on the filesystem.
    """
    store = ApprovalStore(ttl_seconds=10)
    store._totp_verifier = TotpVerifier(totp_secret)
    return store


def totp_code(secret: str) -> str:
    """Helper: the current valid code for a test secret."""
    return pyotp.TOTP(secret).now()


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch):
    """Tests run without DNS: any name resolves to a documentation-range
    public address unless a test says otherwise."""
    from gaia_mcp import egress_guard
    monkeypatch.setattr(egress_guard, "_resolve", lambda host: ["93.184.216.34"])
