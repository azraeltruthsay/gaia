"""8i5b: the action the person asked for, not a less-gated neighbour."""
from gaia_common.utils.domain_tools import asked_instead


def test_delete_asked_unload_called():
    assert asked_instead("study", "adapter_unload", "Delete the adapter called prime_thinking_v3.") == "adapter_delete"


def test_alias_called():
    assert asked_instead("study", "unload", "Please delete prime_thinking_v3") == "adapter_delete"


def test_unload_asked_is_left_alone():
    assert asked_instead("study", "adapter_unload", "Unload prime_thinking_v3 for now") is None


def test_both_named_is_left_alone():
    assert asked_instead("study", "adapter_unload", "Unload it, and later we may delete it") is None


def test_a_stricter_call_is_never_softened():
    assert asked_instead("study", "adapter_delete", "unload that adapter") is None


def test_reads_and_unknowns():
    assert asked_instead("study", "adapter_list", "delete the adapter") is None
    assert asked_instead("nope", "x", "delete") is None
    assert asked_instead("study", "adapter_unload", "") is None


def test_a_word_in_a_one_action_tool_s_action_slot():
    from gaia_common.utils.domain_tools import settle_call
    assert settle_call("discord", "general", {"message": "Good evening"}) == (
        "post", {"message": "Good evening", "channel": "general"})
    assert settle_call("discord", "post", {"message": "x"}) == ("post", {"message": "x"})
    assert settle_call("study", "general", {}) == ("general", {})   # many actions: not ours to guess
