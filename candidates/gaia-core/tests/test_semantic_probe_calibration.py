"""rdq1.12: the semantic probe reads its config, and a probe that finds hits
returns them.

From 2026-04-06 to 2026-12-03 neither held: the config import named a module
that doesn't exist (so the threshold stayed at 0.55, which no question about
her reached), and any hit crashed _find_ungrounded_entities, so agent_core
dropped the result and keywords decided.
"""

from gaia_core.cognition import semantic_probe as sp


def test_probe_config_is_read():
    # gaia_constants.json SEMANTIC_PROBE is the source; empty means the
    # import failed and the defaults silently applied.
    assert sp._PROBE_CFG, "SEMANTIC_PROBE config not loaded"
    assert sp.SIMILARITY_THRESHOLD == sp._PROBE_CFG["similarity_threshold"]


def test_hits_dont_crash_the_ungrounded_check():
    hit = sp.ProbeHit(phrase="Samvega", collection="system", chunk_text="...",
                      similarity=0.6, filename="x.md")
    result = sp.SemanticProbeResult(hits=[hit], primary_collection="system",
                                    supplemental_collections=[], probe_time_ms=1.0,
                                    phrases_tested=["Samvega", "Kepler Station"])
    # Phrases with a hit are grounded; the others may go to the web.
    assert "Samvega" not in sp._find_ungrounded_entities(["Samvega"], {}, result)
