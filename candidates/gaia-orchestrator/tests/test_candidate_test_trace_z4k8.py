"""z4k8: the candidate test runner can report which lines of one file the
tests ran, leaving out CodeMind's own test."""
import pytest
from pydantic import ValidationError

from gaia_orchestrator.main import CandidateTestRequest, candidate_test_command


def test_trace_adds_the_plugin_and_its_settings():
    cmd = candidate_test_command("/app", ["tests/test_a.py"], "n", "gaia_core/models/x.py", "tests/test_hers.py")
    assert "GAIA_TRACE_FILE=gaia_core/models/x.py" in cmd and "GAIA_TRACE_EXCLUDE=tests/test_hers.py" in cmd
    i = cmd.index("gaia_common.utils.codemind_trace")
    assert cmd[i - 1] == "-p" and i < cmd.index("tests/test_a.py")


def test_without_trace_the_command_is_as_before():
    cmd = candidate_test_command("/app", ["tests/test_a.py"], "n")
    assert "gaia_common.utils.codemind_trace" not in cmd and not any("GAIA_TRACE" in c for c in cmd)


@pytest.mark.parametrize("bad", ["../etc/passwd.py", "/abs/x.py", "gaia_core/x.py; rm", "gaia_core/../x.py"])
def test_trace_paths_are_checked(bad):
    with pytest.raises(ValidationError):
        CandidateTestRequest(service="gaia-core", paths=["tests/test_a.py"], trace_file=bad)
