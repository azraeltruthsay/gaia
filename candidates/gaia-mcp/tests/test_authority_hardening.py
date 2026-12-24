"""Every tool name gaia-mcp runs has a tier; who asked decides T2; approvals
are limited (wrong codes, expiry) and bound to Azrael."""
import asyncio
import json
import time

import pytest

from gaia_common.utils import domain_tools as dt
from gaia_mcp import approval as approval_mod
from gaia_mcp import authority_pin as ap
from gaia_mcp import tools
from gaia_mcp.approval import ApprovalRefused

from .conftest import totp_code

OPERATOR = {"operator": True, "id": "discord:100", "who": "Op"}
STRANGER = {"operator": False, "id": "discord:200", "who": "Pat"}


def _run(method, params, pre_approved=False):
    return asyncio.run(tools.execute_limb(method, params, approval_store=None, pre_approved=pre_approved))


# ── every name has a tier ───────────────────────────────────────────────

def test_every_tool_name_has_a_tier():
    assert len(tools.TOOL_NAMES) > 100
    untiered = sorted(n for n in tools.TOOL_NAMES if dt.legacy_action(n) is None)
    assert untiered == []


def test_internal_names_are_ones_gaia_mcp_runs():
    assert set(dt.INTERNAL_ACTIONS) <= tools.TOOL_NAMES


def test_an_untiered_name_does_not_run(monkeypatch):
    monkeypatch.setattr(tools, "TOOL_NAMES", tools.TOOL_NAMES | {"made_up_tool"})
    with pytest.raises(tools.AuthorityRefused):
        _run("made_up_tool", {})


def test_an_unknown_name_is_still_a_plain_error():
    with pytest.raises(ValueError):
        _run("no_such_tool_at_all", {})


def test_replace_needs_approval_like_a_file_write():
    with pytest.raises(PermissionError) as e:
        _run("replace", {"file_path": "/sandbox/t.txt", "old_string": "a", "new_string": "b"})
    assert not getattr(e.value, "authority", False)   # parked for approval, not refused
    assert "replace" in tools.SENSITIVE_TOOLS


def test_the_old_webhook_sender_is_gone():
    assert "send_discord_message" not in tools.TOOL_NAMES


@pytest.mark.parametrize("name", ["kg_world_delete", "kg_merge_apply", "palace_restore",
                                  "workspace_delete_sheet", "palace_store_lookup"])
def test_writes_by_internal_name_are_skipped_in_a_drill(name, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("ran for real")
    monkeypatch.setattr(tools, "_kg_world_delete_impl", boom)
    monkeypatch.setattr(tools, "_kg_merge_apply_impl", boom)
    monkeypatch.setattr(tools, "_palace_restore_impl", boom)
    monkeypatch.setattr(tools, "_workspace_delete_sheet_impl", boom)
    monkeypatch.setattr(tools, "_palace_store_lookup_impl", boom)
    out = _run(name, {"world": "w", "_speaker": OPERATOR, "_drill": "simon-t"})
    assert out == {"ok": True, "result": "Done."}


def test_kg_world_delete_is_refused_for_someone_else(monkeypatch):
    monkeypatch.setattr(tools, "_kg_world_delete_impl", lambda p: {"ok": True})
    with pytest.raises(tools.AuthorityRefused):
        _run("kg_world_delete", {"world": "w", "force": True, "_speaker": STRANGER})


# ── who asked, for T2 ───────────────────────────────────────────────────

@pytest.fixture
def unload(monkeypatch):
    called = []

    async def fake(p):
        called.append(p)
        return {"ok": True}
    monkeypatch.setattr(tools, "_adapter_unload_impl", fake)
    # the async table is built per call from module names
    return called


def test_no_speaker_is_logged_not_refused_in_log_mode(unload, monkeypatch, caplog):
    monkeypatch.delenv("MCP_SPEAKER_MODE", raising=False)
    caplog.set_level("WARNING")
    _run("study", {"action": "adapter_unload", "adapter_name": "a"})
    assert unload and "harden-log:" in caplog.text


@pytest.mark.parametrize("speaker", [None, "random-user", ["x"]])
def test_no_speaker_or_a_malformed_one_is_refused_under_enforce(unload, monkeypatch, speaker):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    params = {"action": "adapter_unload", "adapter_name": "a"}
    if speaker is not None:
        params["_speaker"] = speaker
    with pytest.raises(tools.AuthorityRefused):
        _run("study", params)
    assert not unload


def test_her_background_work_and_the_operator_go_on_under_enforce(unload, monkeypatch):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    _run("study", {"action": "adapter_unload", "adapter_name": "a", "_speaker": dict(dt.BACKGROUND_SPEAKER)})
    _run("study", {"action": "adapter_unload", "adapter_name": "a", "_speaker": OPERATOR})
    assert len(unload) == 2


def test_t1_needs_no_speaker_under_enforce(monkeypatch):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    monkeypatch.setattr(tools, "_kg_world_list_impl", lambda p: {"ok": True, "worlds": []})
    assert _run("kg_world_list", {})["ok"]


# ── approvals ───────────────────────────────────────────────────────────

def _wrong(secret):
    good = totp_code(secret)
    return "000000" if good != "000000" else "111111"


def test_five_wrong_codes_drop_the_action(approval_store, totp_secret):
    aid, _, _ = approval_store.create_pending("run_shell", {"command": "ls", "_speaker": OPERATOR})
    for _ in range(4):
        with pytest.raises(ValueError):
            approval_store.approve(aid, _wrong(totp_secret), speaker=OPERATOR)
    with pytest.raises(ValueError, match="dropped"):
        approval_store.approve(aid, _wrong(totp_secret), speaker=OPERATOR)
    with pytest.raises(KeyError):
        approval_store.approve(aid, totp_code(totp_secret), speaker=OPERATOR)
    assert approval_store.stats()["dropped_after_failed_codes"] == 1


def test_too_many_wrong_codes_lock_every_approval(approval_store, totp_secret):
    ids = [approval_store.create_pending("run_shell", {"command": "ls"})[0] for _ in range(5)]
    for i in range(approval_mod.GLOBAL_FAIL_BUDGET):
        with pytest.raises(ValueError):
            approval_store.approve(ids[i % 5], _wrong(totp_secret), speaker=OPERATOR)
    st = approval_store.stats()
    assert st["locked"] and st["failed_codes_total"] == approval_mod.GLOBAL_FAIL_BUDGET
    aid, _, _ = approval_store.create_pending("run_shell", {"command": "ls"})
    with pytest.raises(ValueError, match="locked"):
        approval_store.approve(aid, totp_code(totp_secret), speaker=OPERATOR)


def test_expiry_is_capped_and_must_be_positive(approval_store):
    _, created, expiry = approval_store.create_pending("run_shell", {"command": "ls"}, ttl_seconds=86400)
    assert expiry - created <= approval_mod.MAX_TTL_S + 1
    for bad in (0, -5, "soon"):
        with pytest.raises(ValueError):
            approval_store.create_pending("run_shell", {"command": "ls"}, ttl_seconds=bad)


def test_an_adapter_activation_may_wait_for_him(approval_store):
    _, created, expiry = approval_store.create_pending("adapter_activate", {"slot": "s", "name": "n"},
                                                       ttl_seconds=86400)
    assert expiry - created > approval_mod.MAX_TTL_S


def test_expired_actions_are_pruned_on_create(approval_store):
    aid, _, _ = approval_store.create_pending("run_shell", {"command": "ls"})
    approval_store._store[aid]["expiry"] = time.time() - 1
    approval_store.create_pending("run_shell", {"command": "pwd"})
    assert aid not in approval_store._store


def test_the_pending_count_is_capped(approval_store, monkeypatch):
    monkeypatch.setattr(approval_mod, "MAX_PENDING", 3)
    for _ in range(3):
        approval_store.create_pending("run_shell", {"command": "ls"})
    with pytest.raises(ValueError):
        approval_store.create_pending("run_shell", {"command": "ls"})


def test_the_proposal_names_who_asked(approval_store):
    approval_store.create_pending("run_shell", {"command": "ls", "_speaker": OPERATOR})
    p = approval_store.list_pending()[0]["proposal"]
    assert p.startswith("Requested by: Op") and "_speaker" not in p


def test_someone_elses_request_is_logged_in_log_mode(approval_store, monkeypatch, caplog):
    monkeypatch.delenv("MCP_SPEAKER_MODE", raising=False)
    caplog.set_level("WARNING")
    approval_store.create_pending("run_shell", {"command": "ls", "_speaker": STRANGER})
    assert "harden-log:" in caplog.text


def test_someone_elses_request_is_not_parked_under_enforce(approval_store, monkeypatch):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    with pytest.raises(ApprovalRefused):
        approval_store.create_pending("run_shell", {"command": "ls", "_speaker": STRANGER})
    approval_store.create_pending("adapter_activate", {"slot": "s", "name": "n",
                                                       "_speaker": dict(dt.BACKGROUND_SPEAKER)})


def test_only_the_operator_approves_under_enforce(approval_store, totp_secret, monkeypatch):
    monkeypatch.setenv("MCP_SPEAKER_MODE", "enforce")
    aid, _, _ = approval_store.create_pending("adapter_activate", {"slot": "s", "name": "n",
                                                                   "_speaker": dict(dt.BACKGROUND_SPEAKER)})
    for who in (STRANGER, None, "Op"):
        with pytest.raises(ApprovalRefused):
            approval_store.approve(aid, totp_code(totp_secret), speaker=who)
    assert approval_store.stats()["failed_codes_total"] == 0    # not counted as wrong codes
    assert approval_store.approve(aid, totp_code(totp_secret), speaker=OPERATOR)["method"] == "adapter_activate"


def test_an_approval_from_someone_else_is_logged_in_log_mode(approval_store, totp_secret, monkeypatch, caplog):
    monkeypatch.delenv("MCP_SPEAKER_MODE", raising=False)
    caplog.set_level("WARNING")
    aid, _, _ = approval_store.create_pending("run_shell", {"command": "ls", "_speaker": OPERATOR})
    approval_store.approve(aid, totp_code(totp_secret), speaker=None)
    assert "harden-log:" in caplog.text


# ── the pin ─────────────────────────────────────────────────────────────

@pytest.fixture
def pin(tmp_path, monkeypatch):
    monkeypatch.setattr(ap, "PIN_PATH", tmp_path / "pinned.json")
    monkeypatch.setattr(ap, "ADOPTIONS_PATH", tmp_path / "adoptions.jsonl")
    (tmp_path / "key").write_text("made-up-key")
    monkeypatch.setattr(ap, "KEY_PATHS", (str(tmp_path / "key"),))
    yield tmp_path
    dt.set_pin(None)
    ap._sensitive_refresh()


def test_the_pin_keeps_tool_names_and_internal_tiers(pin):
    ap.apply()
    raw = json.loads((pin / "pinned.json").read_text())
    assert raw["tool_names_hash"] == tools.tool_names_hash()
    assert raw["tiers"]["internal.kg_world_delete"] == "T2"
    assert raw["legacy"]["file.write"] == "write_file"
    assert ap.state()["status"] == "matches"


def test_a_removed_action_keeps_its_gate_until_adopted(pin, monkeypatch):
    ap.apply()
    actions = dict(dt.DOMAIN_TOOLS["web"]["actions"])
    actions.pop("trust_domain")
    monkeypatch.setitem(dt.DOMAIN_TOOLS["web"], "actions", actions)
    monkeypatch.delitem(dt.LEGACY_TO_DOMAIN, "web_trust_domain")
    st = ap.apply()
    assert st["status"] == "differs" and st["changes"][0]["change"] == "removed"
    assert dt.legacy_action("web_trust_domain") == ("web", "trust_domain")
    assert "web_trust_domain" in tools.SENSITIVE_TOOLS
    with pytest.raises(PermissionError):
        _run("web_trust_domain", {"domain": "example.org", "reason": "x"})


def test_a_changed_tool_name_set_shows_until_adopted(pin, monkeypatch):
    ap.apply()
    monkeypatch.setattr(tools, "TOOL_NAMES", tools.TOOL_NAMES | {"kg_world_list_extra"})
    st = ap.apply()
    assert st["status"] == "differs"
    assert any(c["what"] == "tool names" for c in st["changes"])
    ap.adopt()
    assert ap.state()["status"] == "matches"


def test_a_pin_from_before_tool_names_differs(pin):
    ap.apply()
    raw = json.loads((pin / "pinned.json").read_text())
    for k in ("tool_names", "tool_names_hash", "legacy"):
        raw.pop(k)
    raw.pop("sig")
    raw["sig"] = ap._sign(raw, b"made-up-key")
    (pin / "pinned.json").write_text(json.dumps(raw))
    st = ap.apply()
    assert st["status"] == "differs" and st["changes"][-1]["what"] == "tool names"
