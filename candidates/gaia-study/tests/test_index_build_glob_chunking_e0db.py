"""/index/build honours doc_glob and chunking; /index/add chunks (e0db).

A study keeps its notes beside the pages it read and a report; only the
notes are knowledge (KNOWLEDGE_BASES studies: doc_glob */notes/*.md). The
build used to walk every file unchunked and so would replace the notes-only
chunked index scripts/build_knowledge_indexes.py made.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gaia_study import indexer as indexer_mod
from gaia_study.indexer import VectorIndexer


class _FakeModel:
    """Stands in for the embedding model: a tiny deterministic vector."""

    def encode(self, text):
        return [float(len(text)), float(sum(map(ord, text[:50])) % 97), 1.0]


LONG_NOTE = "\n\n".join(
    f"Paragraph {i} about the made-up river Quillon and its ferrymen." * 4
    for i in range(30)
)  # ~7000 chars: several 512-token (~2048-char) chunks


@pytest.fixture
def kb(tmp_path: Path, monkeypatch):
    """A temp knowledge dir with a study laid out the way study runs write it."""
    knowledge = tmp_path / "knowledge"
    study = knowledge / "studies" / "quillon_river"
    (study / "notes").mkdir(parents=True)
    (study / "sources").mkdir()
    (study / "notes" / "ferries.md").write_text(LONG_NOTE)
    (study / "notes" / "short.md").write_text("# Tolls\n\nThe toll is two copper bits.\n")
    (study / "notes" / "empty.md").write_text("  \n")
    (study / "sources" / "page1.txt").write_text("Raw page text the study read. " * 20)
    (study / "report.json").write_text('{"made_up": "report", "pairs": 12}')
    (knowledge / "studies" / "README.md").write_text("Top-level readme, not a note.")

    configs = {
        "studies": {"doc_dir": "studies", "doc_glob": "*/notes/*.md"},
        "plain": {"doc_dir": "plain_docs"},
    }
    plain = knowledge / "plain_docs"
    plain.mkdir()
    (plain / "a.md").write_text("Alpha document about lanterns. " * 5)
    (plain / "sub").mkdir()
    (plain / "sub" / "b.txt").write_text("Beta document about kites. " * 5)
    (plain / "image.png").write_bytes(b"\x89PNG not text at all")
    (plain / "tiny.md").write_text("hi")

    monkeypatch.setattr(indexer_mod, "_kb_config", lambda name: dict(configs.get(name, {})))
    monkeypatch.setattr(indexer_mod, "_confidence_tier", lambda name: "studied")
    monkeypatch.setenv("KNOWLEDGE_DIR", str(knowledge))
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vector_store"))
    monkeypatch.setattr(VectorIndexer, "model", property(lambda self: _FakeModel()))
    return knowledge


def test_build_honours_configured_doc_glob_and_chunks(kb):
    vi = VectorIndexer("studies")
    counts = vi.build_index_from_docs()

    files = {Path(d["filename"]).name for d in vi.index["docs"]}
    assert files == {"ferries.md", "short.md"}  # no sources, report, README
    assert counts["files"] == 2
    assert counts["skipped"] == 1  # empty.md
    assert counts["errors"] == 0
    assert counts["doc_glob"] == "*/notes/*.md"
    assert counts["chunks"] == len(vi.index["docs"]) == len(vi.index["embeddings"])

    ferries = [d for d in vi.index["docs"] if d["filename"].endswith("ferries.md")]
    assert len(ferries) > 1
    assert all(len(d["text"]) <= 512 * 4 for d in ferries)
    assert [d["chunk_idx"] for d in ferries] == list(range(len(ferries)))
    assert all(d["total_chunks"] == len(ferries) for d in ferries)
    assert all(d["confidence_tier"] == "studied" for d in vi.index["docs"])

    status = vi.get_status()
    assert status["file_count"] == 2
    assert status["doc_count"] == counts["chunks"]
    assert status["last_build"] == counts


def test_build_chunking_parameters_change_the_chunks(kb):
    vi = VectorIndexer("studies")
    big = vi.build_index_from_docs()["chunks"]
    small = vi.build_index_from_docs(chunk_size=128, chunk_overlap=16)
    assert small["chunks"] > big
    assert small["chunk_size"] == 128 and small["chunk_overlap"] == 16
    assert all(len(d["text"]) <= 128 * 4 for d in vi.index["docs"])


def test_explicit_doc_glob_overrides_config(kb):
    vi = VectorIndexer("studies")
    counts = vi.build_index_from_docs(doc_glob="*/sources/*.txt")
    assert {Path(d["filename"]).name for d in vi.index["docs"]} == {"page1.txt"}
    assert counts["files"] == 1


def test_default_walk_without_doc_glob_unchanged(kb):
    vi = VectorIndexer("plain")
    counts = vi.build_index_from_docs()
    assert {Path(d["filename"]).name for d in vi.index["docs"]} == {"a.md", "b.txt"}
    assert counts["files"] == 2
    assert counts["skipped"] == 1  # tiny.md; image.png never considered
    assert counts["doc_glob"] is None


def test_bad_chunking_rejected(kb):
    vi = VectorIndexer("studies")
    with pytest.raises(ValueError):
        vi.build_index_from_docs(chunk_size=64, chunk_overlap=64)


def test_add_document_chunks(kb):
    vi = VectorIndexer("studies")
    note = kb / "studies" / "quillon_river" / "notes" / "ferries.md"
    added = vi.add_document(str(note))
    assert added > 1
    assert len(vi.index["docs"]) == added == len(vi.index["embeddings"])
    assert all(d["total_chunks"] == added for d in vi.index["docs"])


@pytest.fixture
def client(kb):
    from gaia_study.server import create_app
    return TestClient(create_app())


def test_http_build_uses_glob_and_reports_counts(client):
    r = client.post("/index/build", json={"knowledge_base_name": "studies"})
    assert r.status_code == 200
    body = r.json()
    assert body["doc_glob"] == "*/notes/*.md"
    assert body["chunk_size"] == 512 and body["chunk_overlap"] == 64

    status = client.get("/index/studies/status").json()  # build ran as background task
    assert status["file_count"] == 2
    assert status["last_build"]["files"] == 2
    assert status["last_build"]["chunks"] == status["doc_count"]


def test_http_build_passes_glob_and_chunking(client):
    r = client.post("/index/build", json={
        "knowledge_base_name": "studies", "doc_glob": "*/notes/short.md",
        "chunk_size": 128, "chunk_overlap": 0,
    })
    assert r.status_code == 200
    last = client.get("/index/studies/status").json()["last_build"]
    assert last == {"files": 1, "chunks": 1, "skipped": 0, "errors": 0,
                    "doc_glob": "*/notes/short.md", "chunk_size": 128, "chunk_overlap": 0}


def test_http_bad_chunking_is_422(client):
    r = client.post("/index/build", json={
        "knowledge_base_name": "studies", "chunk_size": 64, "chunk_overlap": 64})
    assert r.status_code == 422
    r = client.post("/index/build", json={"knowledge_base_name": "studies", "chunk_size": 0})
    assert r.status_code == 422


def test_http_add_reports_chunks(client, kb):
    note = kb / "studies" / "quillon_river" / "notes" / "ferries.md"
    r = client.post("/index/add", json={"knowledge_base_name": "studies",
                                        "file_path": str(note)})
    assert r.status_code == 200
    assert r.json()["chunks"] > 1
