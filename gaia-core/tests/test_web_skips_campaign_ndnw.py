"""ndnw: a question naming the private campaign never goes to a web search."""
from gaia_core.cognition import knowledge_router as kr


def test_campaign_name_keeps_the_query_off_the_web(monkeypatch):
    called = []
    import gaia_core.utils.mcp_client as mc
    monkeypatch.setattr(mc, "call_jsonrpc", lambda method, params, **k: called.append(params) or {})
    import gaia_core.cognition.campaign_scope as cs
    monkeypatch.setattr(cs, "campaign_entries_in", lambda text: ["Oakden"] if "Oakden" in text else [])
    assert kr._query_web("What kind of place is Oakden?") == []
    assert called == []
    kr._query_web("What is the boiling point of water?")
    assert called and called[0]["query"].startswith("What is the boiling point")


def test_a_failed_name_check_does_not_block_the_web(monkeypatch):
    import gaia_core.cognition.campaign_scope as cs

    def boom(text):
        raise RuntimeError("no campaign")
    monkeypatch.setattr(cs, "campaign_entries_in", boom)
    assert kr._names_campaign("anything") is False
