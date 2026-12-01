"""tzaa: a test's SessionManager never writes her real sessions.json."""
from gaia_core.config import get_config
from gaia_core.memory.session_manager import SessionManager


def test_session_store_is_scratch():
    sm = SessionManager(get_config())
    assert not sm.state_file.startswith("/shared/"), sm.state_file
