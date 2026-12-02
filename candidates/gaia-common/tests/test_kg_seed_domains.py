"""The KG seed names gaia-mcp's tool domains from DOMAIN_TOOLS, their one
source (rdq1: it read a gaia_constants key that doesn't exist)."""
from gaia_common.utils.domain_tools import DOMAIN_TOOLS
from gaia_common.utils.knowledge_graph import KnowledgeGraph


def test_seed_names_every_tool_domain(tmp_path):
    kg = KnowledgeGraph(db_path=str(tmp_path / "kg.sqlite"))
    kg.seed_from_gaia_constants({})
    rows = kg.query_relationship("exposes_domain")
    seeded = {(r.get("subject"), r.get("object")) for r in rows}
    assert {("gaia-mcp", d) for d in DOMAIN_TOOLS} <= seeded
