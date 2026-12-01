#!/usr/bin/env python3
"""Print knowledge/blueprints/AUTHORITY_TIERS.md from the tiers in code (2nzm.6).
The blueprints mount is read-only in containers, so it prints; from the repo:

    docker exec -i gaia-core-candidate python3 - < scripts/render_authority_tiers.py \\
        > knowledge/blueprints/AUTHORITY_TIERS.md

tests/test_authority_tiers_doc.py (gaia-core) fails when the file and the code differ.
"""
import sys

from gaia_common.utils.domain_tools import render_tier_table

sys.stdout.write(render_tier_table())
