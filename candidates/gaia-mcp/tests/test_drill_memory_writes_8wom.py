"""8wom: inside a drill, lookup feedback and disputes change nothing."""
import inspect

from gaia_mcp import tools


def test_memory_feedback_is_a_drill_write():
    assert {"palace_lookup_feedback", "palace_dispute_lookup", "palace_record_check"} <= tools._DRILL_MEMORY_WRITES


def test_the_drill_gate_checks_them():
    src = inspect.getsource(tools)
    assert "method in writing_legacy_tools() or method in _DRILL_MEMORY_WRITES" in src
