"""
Vector Indexer (with local embedding support)
- Uses MiniLM or compatible model for embedding/query.
"""
"""
Vector Indexer (with local embedding support)
- Uses MiniLM or compatible model for embedding/query.

This module intentionally avoids importing sentence_transformers at top-level
because that package pulls in torch/CUDA. All SentenceTransformer imports
are done lazily inside the functions or class methods that actually need them.
"""

import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger("GAIA.VectorIndexer")

EMBED_MODEL_PATH = "/models/all-MiniLM-L6-v2"

# Chunking configuration
DEFAULT_CHUNK_SIZE = 512  # tokens (roughly 4 chars per token)
DEFAULT_CHUNK_OVERLAP = 64  # tokens overlap between chunks

# Lazy import to avoid circular dependencies
# Config will be imported when needed from gaia_core
Config = None


def _chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks for better semantic retrieval.

    Args:
        text: The full document text
        chunk_size: Target size in tokens (approx 4 chars per token)
        overlap: Number of tokens to overlap between chunks

    Returns:
        List of dicts with 'text', 'start_char', 'end_char', 'chunk_idx'
    """
    if not text or not text.strip():
        return []

    # Approximate chars per chunk (4 chars ≈ 1 token)
    char_chunk_size = chunk_size * 4
    char_overlap = overlap * 4

    # If text is smaller than one chunk, return as-is
    if len(text) <= char_chunk_size:
        return [{
            'text': text,
            'start_char': 0,
            'end_char': len(text),
            'chunk_idx': 0
        }]

    chunks = []
    start = 0
    chunk_idx = 0

    while start < len(text):
        end = start + char_chunk_size

        # If not at the end, try to break at a sentence or paragraph boundary
        if end < len(text):
            # Look for paragraph break first (within last 20% of chunk)
            search_start = start + int(char_chunk_size * 0.8)
            para_break = text.rfind('\n\n', search_start, end)
            if para_break > search_start:
                end = para_break + 2  # Include the newlines
            else:
                # Look for sentence break
                for punct in ['. ', '.\n', '! ', '!\n', '? ', '?\n']:
                    sent_break = text.rfind(punct, search_start, end)
                    if sent_break > search_start:
                        end = sent_break + len(punct)
                        break
        else:
            end = len(text)

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                'text': chunk_text,
                'start_char': start,
                'end_char': end,
                'chunk_idx': chunk_idx
            })
            chunk_idx += 1

        # Move start forward, accounting for overlap
        start = end - char_overlap
        if start >= len(text) - char_overlap:
            break

    logger.debug(f"[CHUNK] Split text ({len(text)} chars) into {len(chunks)} chunks")
    return chunks


def _get_config():
    """Lazy load Config to avoid circular imports."""
    global Config
    if Config is None:
        try:
            from gaia_core.config import Config as _Config
            Config = _Config
        except ImportError:
            try:
                from gaia_common.config import Config as _Config
                Config = _Config
            except ImportError:
                # Fallback for standalone use
                class Config:
                    pass
    return Config()


_MODELS: Dict[str, Any] = {}


def _shared_model(model_path: str):
    """One SentenceTransformer per path for the process (each collection
    loaded its own copy)."""
    if model_path not in _MODELS:
        from sentence_transformers import SentenceTransformer as _ST
        _MODELS[model_path] = _ST(model_path, device='cpu')
    return _MODELS[model_path]


# rdq1.7: a turn's semantic probe embedded each phrase once per collection
# (6 collections: 8 phrases = 48 encodes, ~4 s under load). Every collection
# uses the same model, so an embedding is computed once and reused; misses
# are encoded together (8 phrases: 31 ms batched, 224 ms one at a time).
_EMBED_CACHE_MAX = 512
_EMBEDS: "OrderedDict[tuple, Any]" = OrderedDict()


def embed_texts(model, texts: List[str]) -> List[Any]:
    """Unit-normalized float32 embeddings for texts, cached per model."""
    import numpy as np
    key = id(model)
    missing = list(dict.fromkeys(t for t in texts if (key, t) not in _EMBEDS))
    if missing:
        vecs = np.asarray(model.encode(missing), dtype=np.float32).reshape(len(missing), -1)
        for t, v in zip(missing, vecs):
            n = float(np.linalg.norm(v)) or 1.0
            _EMBEDS[(key, t)] = (model, v / n)   # holding the model keeps id() unique
    out = []
    for t in texts:
        _EMBEDS.move_to_end((key, t))
        out.append(_EMBEDS[(key, t)][1])
    while len(_EMBEDS) > _EMBED_CACHE_MAX:
        _EMBEDS.popitem(last=False)
    return out


def warm_embeddings(texts: List[str], model_path: str = None) -> None:
    """Embed texts in one batch before they're queried across collections."""
    if texts:
        embed_texts(_shared_model(model_path or EMBED_MODEL_PATH), list(texts))


class VectorIndexer:
    """
    Singleton VectorIndexer wrapper expected by MCPClient.

    Provides a stable `instance()` entrypoint and a `query(query, top_k)` method
    that returns a list of scored results. This wraps the existing helper
    functions so older code can import `VectorIndexer` safely.
    """

    _instances = {}

    def __init__(self, knowledge_base_name: str = "system", model_path: str = EMBED_MODEL_PATH):
        self.knowledge_base_name = knowledge_base_name
        self.model_path = model_path

        global_config = _get_config()
        self.knowledge_bases_config = getattr(global_config, 'constants', {}).get("KNOWLEDGE_BASES", {})

        self.kb_config = self.knowledge_bases_config.get(self.knowledge_base_name)
        if not self.kb_config:
            raise ValueError(f"Knowledge base '{self.knowledge_base_name}' not found in configuration.")

        self.doc_dir = Path(global_config.KNOWLEDGE_DIR) / self.kb_config["doc_dir"]
        self.vector_store_dir = Path(global_config.KNOWLEDGE_DIR) / self.kb_config["vector_store_dir"]
        self.index_path = self.vector_store_dir / "index.json"

        try:
            self.model = _shared_model(self.model_path)
        except Exception as e:
            logger.error(f"Failed to load SentenceTransformer model from {self.model_path}: {e}")
            self.model = None
        self._index_mtime = None
        self._matrix = None   # normalized embeddings, built on first query after a load
        self.index = self.load_vector_index()

    @classmethod
    def instance(cls, knowledge_base_name: str = "system"):
        if knowledge_base_name not in cls._instances:
            cls._instances[knowledge_base_name] = cls(knowledge_base_name)
        return cls._instances[knowledge_base_name]

    def load_vector_index(self) -> Dict[str, Any]:
        self._matrix = None
        try:
            self._index_mtime = self.index_path.stat().st_mtime_ns
        except OSError:
            self._index_mtime = None
        if self.index_path.exists():
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                doc_count = len(data.get("docs", []))
                if doc_count == 0:
                    logger.warning(
                        f"Vector index at '{self.index_path}' exists but is EMPTY. "
                        f"Run build_index_from_docs() to populate it from '{self.doc_dir}'."
                    )
                else:
                    logger.info(f"Loaded vector index for '{self.knowledge_base_name}' with {doc_count} documents.")
                return data
        else:
            logger.warning(
                f"Vector index not found at '{self.index_path}'. "
                f"Run build_index_from_docs() to create it from '{self.doc_dir}'."
            )
            return {"docs": [], "embeddings": []}

    def save_vector_index(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.index, f)
        # What's in memory is what's on disk now: keep it, re-score from it.
        self._matrix = None
        try:
            self._index_mtime = self.index_path.stat().st_mtime_ns
        except OSError:
            self._index_mtime = None

    def refresh_index(self):
        """Reload when the file on disk changed (another process rebuilt it).
        rdq1.7: this re-read the whole JSON on every query, once per phrase
        per collection: ~1.3 s of a turn's semantic probe."""
        try:
            mtime = self.index_path.stat().st_mtime_ns
        except OSError:
            mtime = None
        if mtime != self._index_mtime:
            self.index = self.load_vector_index()

    def _infer_confidence_tier(self) -> str:
        """Map this indexer's knowledge base name to an epistemic confidence tier."""
        tier_map = {
            "system": "verified",
            "blueprints": "curated",
            "dnd_campaign": "curated",
            "research": "researched",
            "studies": "studied",
        }
        return tier_map.get(self.knowledge_base_name, "curated")

    def build_index_from_docs(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP, confidence_tier: str = None) -> bool:
        """Walk the configured doc_dir and (re)build the vector index with chunking.

        Args:
            chunk_size: Target chunk size in tokens (default 512)
            chunk_overlap: Overlap between chunks in tokens (default 64)
            confidence_tier: Epistemic confidence tier for all docs (auto-inferred if None)
        """
        logger.info(f"Building index for '{self.knowledge_base_name}' from '{self.doc_dir}' (chunk_size={chunk_size}, overlap={chunk_overlap})")
        if not self.model:
            raise RuntimeError("Embedding model not available: SentenceTransformer not loaded.")

        tier = confidence_tier or self._infer_confidence_tier()
        docs = []
        embeddings = []
        file_count = 0
        chunk_count = 0

        # doc_glob: which files are the knowledge (a study keeps its notes
        # beside the pages it read and its training pairs; only notes count)
        for doc_file in self.doc_dir.glob(self.kb_config.get("doc_glob", "**/*.*")):
            if doc_file.is_file():
                try:
                    with open(doc_file, "r", encoding="utf-8") as f:
                        text = f.read()

                    # Chunk the document
                    chunks = _chunk_text(text, chunk_size, chunk_overlap)
                    file_count += 1

                    for chunk in chunks:
                        doc_entry = {
                            "filename": str(doc_file),
                            "text": chunk['text'],
                            "chunk_idx": chunk['chunk_idx'],
                            "start_char": chunk['start_char'],
                            "end_char": chunk['end_char'],
                            "total_chunks": len(chunks),
                            "confidence_tier": tier,
                        }
                        docs.append(doc_entry)
                        emb = self.model.encode(chunk['text'])
                        embeddings.append(emb.tolist())
                        chunk_count += 1

                except Exception as e:
                    logger.error(f"Error processing file {doc_file}: {e}")
                    continue

        self.index = {"docs": docs, "embeddings": embeddings}
        self.save_vector_index()
        logger.info(f"[CHUNK] Built index: {file_count} files -> {chunk_count} chunks (tier={tier})")
        return True

    def add_document(self, file_path: str, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP, confidence_tier: str = None) -> bool:
        """Add a single document to the vector index with chunking.

        Args:
            file_path: Path to the document file
            chunk_size: Target chunk size in tokens (default 512)
            chunk_overlap: Overlap between chunks in tokens (default 64)
            confidence_tier: Epistemic confidence tier (auto-inferred if None)
        """
        if not self.model:
            raise RuntimeError("Embedding model not available: SentenceTransformer not loaded.")

        doc_file = Path(file_path)
        if not doc_file.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        tier = confidence_tier or self._infer_confidence_tier()

        with open(doc_file, "r", encoding="utf-8") as f:
            text = f.read()

        # Chunk the document
        chunks = _chunk_text(text, chunk_size, chunk_overlap)
        chunk_count = 0

        for chunk in chunks:
            doc_entry = {
                "filename": str(doc_file),
                "text": chunk['text'],
                "chunk_idx": chunk['chunk_idx'],
                "start_char": chunk['start_char'],
                "end_char": chunk['end_char'],
                "total_chunks": len(chunks),
                "confidence_tier": tier,
            }
            self.index["docs"].append(doc_entry)
            embedding = self.model.encode(chunk['text'])
            self.index["embeddings"].append(embedding.tolist())
            chunk_count += 1

        self.save_vector_index()
        logger.info(f"[CHUNK] Added document '{file_path}' as {chunk_count} chunks (tier={tier})")
        return True

    def query(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top_k matches as a list of dicts: {idx, score, filename, text}.

        If the index is empty, returns an empty list.
        """
        if not self.model:
            raise RuntimeError("Embedding model not available: SentenceTransformer not loaded.")
        self.refresh_index()
        if not self.index.get("docs"):
            logger.warning(
                f"Query on '{self.knowledge_base_name}' returned no results: index is empty. "
                f"GAIA will not have knowledge context and may hallucinate. "
                f"Run build_index_from_docs() to populate the index."
            )
            return []
        import numpy as np
        if self._matrix is None:
            m = np.asarray(self.index["embeddings"], dtype=np.float32)
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._matrix = m / norms
        q = embed_texts(self.model, [query])[0]
        sims = (self._matrix @ q).tolist()   # cosine, all docs at once

        idxs = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
        results = []
        for i in idxs:
            doc = self.index["docs"][i]
            results.append({
                "idx": i,
                "score": sims[i],
                "filename": doc.get("filename"),
                "text": doc.get("text"),
                "confidence_tier": doc.get("confidence_tier"),
            })
        return results

# DEPRECATED FUNCTIONS
# These functions are deprecated and will be removed in a future version.
# Use the VectorIndexer class instead.

def embed_gaia_reference() -> bool:
    """
    DEPRECATED: Use VectorIndexer.instance("system").build_index_from_docs() instead.
    """
    return VectorIndexer.instance("system").build_index_from_docs()

def vector_query(query: str) -> str:
    """
    DEPRECATED: Use VectorIndexer.instance("system").query(query) instead.
    """
    results = VectorIndexer.instance("system").query(query, top_k=1)
    if results:
        top_result = results[0]
        return f"Top match: {top_result['filename']}\n\n{top_result['text'][:500]}..."
    return "No knowledge indexed."
