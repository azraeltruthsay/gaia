"""yj81.1: the lookup's summary line says how long each source took. One
lookup took 13 s inside a source no other run could make slow."""
import logging
import time

import gaia_core.cognition.knowledge_router as K


def test_each_source_is_timed_and_logged(monkeypatch, caplog):
    def slow(q):
        time.sleep(0.05)
        return []
    for name in ("_query_system_context", "_query_mempalace", "_query_lookup_memory",
                 "_query_journal", "_query_knowledge_graph"):
        monkeypatch.setattr(K, name, lambda q: [])
    monkeypatch.setattr(K, "_query_studies", slow)
    with caplog.at_level(logging.INFO, logger=K.logger.name):
        ctx = K.ground_query("What is my neighbour's heron called?", intent="chat", skip_web=True)
    assert set(ctx.source_ms) >= {"mempalace", "memory", "studies", "journal"}
    assert ctx.source_ms["studies"] >= 45
    line = next(r.getMessage() for r in caplog.records if "results from" in r.getMessage())
    assert "studies " in line and "other " in line


def test_a_failing_source_still_has_its_time(monkeypatch):
    def boom(q):
        raise RuntimeError("down")
    for name in ("_query_system_context", "_query_mempalace", "_query_lookup_memory",
                 "_query_studies", "_query_knowledge_graph"):
        monkeypatch.setattr(K, name, lambda q: [])
    monkeypatch.setattr(K, "_query_journal", boom)
    ctx = K.ground_query("What is my neighbour's heron called?", intent="chat", skip_web=True)
    assert "journal" in ctx.source_ms


def test_source_times_reads_plainly():
    ctx = K.GroundingContext(elapsed_ms=130.0, source_ms={"mempalace": 30.0, "studies": 90.0})
    assert K.source_times(ctx) == "mempalace 30ms, studies 90ms, other 10ms"
