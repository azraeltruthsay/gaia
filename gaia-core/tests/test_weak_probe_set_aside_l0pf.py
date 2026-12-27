"""l0pf: "I'm thinking of painting my front door" — "thinking" met an AST dump
of her code at 0.43, one hit, and the turn took that knowledge base as its
domain: its chunks went in her prompt and she said she'd ask Azrael about the
door. The probe called it weak; nothing read that."""
import pytest

from gaia_core.cognition import semantic_probe as sp

KB = {"code_architecture": {}, "research": {}}


def _hit(phrase, coll, sim, n=0):
    return sp.ProbeHit(phrase=phrase, collection=coll, chunk_text="...", similarity=sim,
                       filename=f"/k/{coll}/doc{n}.md", chunk_idx=n)


@pytest.fixture
def hits(monkeypatch):
    found = {}
    monkeypatch.setattr(sp, "_probe_single_collection",
                        lambda phrases, cname, k: found.get(cname, []))
    return found


def test_a_single_weak_hit_is_set_aside(hits):
    hits["code_architecture"] = [_hit("thinking", "code_architecture", 0.433)]
    r = sp.probe_collections(["thinking", "painting", "door"], KB)
    assert r.probe_strength == "weak"
    assert r.primary_collection is None and not r.has_hits


def test_a_strong_hit_is_kept(hits):
    hits["research"] = [_hit("Odile", "research", 0.81)]
    r = sp.probe_collections(["Odile"], KB)
    assert r.primary_collection == "research" and r.has_hits


def test_two_moderate_hits_are_kept(hits):
    hits["research"] = [_hit("lighthouse", "research", 0.48, 1), _hit("keeper", "research", 0.46, 2)]
    r = sp.probe_collections(["lighthouse", "keeper"], KB)
    assert r.probe_strength == "moderate" and r.primary_collection == "research"
