"""rdq1.7: the index is re-read only when its file changes (it was re-read
on every query: once per phrase per collection, ~1.3 s of a turn), and the
vectorized cosine ranks exactly as the per-document loop did."""

import json
import os
import time
from unittest.mock import MagicMock

import numpy as np

from gaia_common.utils import vector_indexer as vi


def _indexer(tmp_path, docs, embs):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"docs": docs, "embeddings": embs}))
    ix = vi.VectorIndexer.__new__(vi.VectorIndexer)
    ix.knowledge_base_name = "t"
    ix.index_path = path
    ix.doc_dir = tmp_path
    ix.model = MagicMock()
    ix._matrix = None
    ix.index = ix.load_vector_index()
    return ix, path


def test_reads_the_file_only_when_it_changes(tmp_path, monkeypatch):
    ix, path = _indexer(tmp_path, [{"text": "a"}, {"text": "b"}], [[1, 0], [0, 1]])
    ix.model.encode.return_value = np.array([1.0, 0.0])
    loads = []
    real = vi.VectorIndexer.load_vector_index
    monkeypatch.setattr(vi.VectorIndexer, "load_vector_index",
                        lambda self: loads.append(1) or real(self))
    for _ in range(5):
        assert ix.query("q", top_k=1)[0]["text"] == "a"
    assert loads == []
    path.write_text(json.dumps({"docs": [{"text": "c"}], "embeddings": [[1, 0]]}))
    os.utime(path, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert ix.query("q", top_k=1)[0]["text"] == "c" and loads == [1]


def test_ranking_matches_plain_cosine(tmp_path):
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(40, 8)).tolist()
    ix, _ = _indexer(tmp_path, [{"text": str(i)} for i in range(40)], embs)
    q = rng.normal(size=8)
    ix.model.encode.return_value = q
    want = sorted(range(40), key=lambda i: -float(np.dot(embs[i], q) / (np.linalg.norm(embs[i]) * np.linalg.norm(q))))[:5]
    assert [r["idx"] for r in ix.query("q", top_k=5)] == want
