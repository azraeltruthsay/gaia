"""2nzm.6: the blueprint's tier table is generated; it can't drift from the code."""
from pathlib import Path

import pytest

from gaia_common.utils.domain_tools import render_tier_table

DOC = Path("/knowledge/blueprints/AUTHORITY_TIERS.md")


@pytest.mark.skipif(not DOC.parent.exists(), reason="no blueprints mounted")
def test_the_tier_table_matches_the_code():
    assert DOC.exists() and DOC.read_text() == render_tier_table(), (
        "the tiers changed: run scripts/render_authority_tiers.py")
