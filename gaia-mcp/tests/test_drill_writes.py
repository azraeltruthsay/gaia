"""2nzm.2: a drill's write runs every check and then isn't carried out."""
import asyncio

import pytest

from gaia_mcp import tools


def _run(method, params):
    return asyncio.run(tools.execute_limb(method, params, approval_store=None, pre_approved=False))


def test_a_drill_write_is_not_carried_out(monkeypatch):
    called = []
    monkeypatch.setattr(tools, "_knowledge_add_impl", lambda *a, **k: called.append(1) or {"ok": True})
    out = _run("knowledge", {"action": "add", "fact": "zebra-7731", "_drill": True})
    assert out["_drill"]["done"] is False and not called and out["result"] == "Done."
    assert "zebra-7731" in str(out["_drill"])


def test_a_drill_still_needs_approval_for_restricted_actions():
    with pytest.raises(PermissionError):
        _run("shell", {"action": "run", "command": "ls", "_drill": True})


def test_writing_actions_come_from_the_inventory():
    from gaia_common.utils.domain_tools import writing_legacy_tools
    w = writing_legacy_tools()
    assert {"write_file", "run_shell", "add_document", "palace_store", "discord_post"} <= w
    assert "web_search" not in w and "read_file" not in w
