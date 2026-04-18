"""
rag_pipeline.py
Handles document ingestion, embedding generation, FAISS indexing, and semantic retrieval.
Supports PDF and TXT files.
"""

import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import math
import re

import numpy as np

DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "data/documents"))
FAISS_INDEX_DIR = Path(os.getenv("FAISS_INDEX_DIR", "embeddings/faiss_index"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "tfidf")   # 'tfidf' (built-in) or 'sentence-transformers'
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "250"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
TOP_K = int(os.getenv("TOP_K", "2"))

# ── Lazy-loaded globals ──────────────────────────────────────────────────────
_embedder = None
_faiss_index = None
_chunks: List[str] = []
_chunk_sources: List[str] = []
_tfidf_vocab: dict = {}   # token → col index
_tfidf_idf: np.ndarray = np.array([])   # IDF weights


# ─────────────────────────────────────────────────────────────────────────────
# TF-IDF embedder (zero external dependencies)
# ─────────────────────────────────────────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class _TFIDFEmbedder:
    """Lightweight TF-IDF vectoriser — no sklearn/HuggingFace required."""

    def __init__(self):
        self.vocab: dict = {}
        self.idf: np.ndarray = np.array([])
        self._fitted = False

    def fit(self, corpus: List[str]):
        # Build vocabulary
        all_tokens: set = set()
        for doc in corpus:
            all_tokens.update(_tokenize(doc))
        self.vocab = {tok: i for i, tok in enumerate(sorted(all_tokens))}
        V = len(self.vocab)
        N = len(corpus)

        # Compute IDF
        df = np.zeros(V, dtype=np.float32)
        for doc in corpus:
            toks = set(_tokenize(doc))
            for t in toks:
                if t in self.vocab:
                    df[self.vocab[t]] += 1
        self.idf = np.log((N + 1) / (df + 1)) + 1.0
        self._fitted = True

    def encode(self, texts: List[str], **_) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TFIDFEmbedder not fitted — call fit() first")
        V = len(self.vocab)
        out = np.zeros((len(texts), V), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = _tokenize(text)
            tf: dict = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t, cnt in tf.items():
                if t in self.vocab:
                    j = self.vocab[t]
                    out[i, j] = (cnt / max(len(toks), 1)) * self.idf[j]
            # L2 normalise
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


_tfidf_embedder: Optional[_TFIDFEmbedder] = None


def _get_embedder() -> _TFIDFEmbedder:
    global _tfidf_embedder
    if _tfidf_embedder is None:
        _tfidf_embedder = _TFIDFEmbedder()
    return _tfidf_embedder


# ── Text utilities ────────────────────────────────────────────────────────────

def _chunk_text(text: str, source: str) -> Tuple[List[str], List[str]]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks, sources = [], []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i: i + CHUNK_SIZE])
        chunks.append(chunk)
        sources.append(source)
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks, sources


def _extract_text(file_path: Path) -> str:
    """Extract raw text from PDF or TXT."""
    if file_path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            return f"[PDF read error: {e}]"
    else:  # .txt and others
        return file_path.read_text(encoding="utf-8", errors="ignore")


# ── Index management ─────────────────────────────────────────────────────────

def _index_path():
    return FAISS_INDEX_DIR / "index.faiss"


def _meta_path():
    return FAISS_INDEX_DIR / "meta.pkl"


def build_index(force: bool = False) -> dict:
    """
    Ingest all documents from DOCUMENTS_DIR, embed, and store FAISS index.
    Returns a status dict.
    """
    global _faiss_index, _chunks, _chunk_sources

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    if not force and _index_path().exists():
        return load_index()

    all_chunks, all_sources = [], []
    files = list(DOCUMENTS_DIR.glob("**/*"))
    docs_processed = 0

    for fp in files:
        if fp.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        text = _extract_text(fp)
        if not text.strip():
            continue
        c, s = _chunk_text(text, fp.name)
        all_chunks.extend(c)
        all_sources.extend(s)
        docs_processed += 1

    if not all_chunks:
        return {"status": "empty", "docs": 0, "chunks": 0}

    embedder = _get_embedder()
    embedder.fit(all_chunks)
    vectors = embedder.encode(all_chunks)
    vectors = np.array(vectors, dtype="float32")

    import faiss
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    faiss.write_index(index, str(_index_path()))
    with open(_meta_path(), "wb") as f:
        pickle.dump({"chunks": all_chunks, "sources": all_sources}, f)

    _faiss_index = index
    _chunks = all_chunks
    _chunk_sources = all_sources

    return {"status": "built", "docs": docs_processed, "chunks": len(all_chunks)}


def load_index() -> dict:
    """Load existing FAISS index from disk."""
    global _faiss_index, _chunks, _chunk_sources

    if not _index_path().exists():
        return {"status": "not_found"}

    import faiss
    _faiss_index = faiss.read_index(str(_index_path()))
    with open(_meta_path(), "rb") as f:
        meta = pickle.load(f)
    _chunks = meta["chunks"]
    _chunk_sources = meta["sources"]

    # Re-fit TF-IDF embedder so query encoding uses the same vocabulary
    embedder = _get_embedder()
    embedder.fit(_chunks)

    return {"status": "loaded", "chunks": len(_chunks)}


def retrieve(query: str, top_k: int = TOP_K, source_filter: str = None) -> List[dict]:
    """
    Semantic search: returns top_k chunks most similar to query.
    Extracts filtering filename from query if applicable.
    """
    if _faiss_index is None:
        load_index()
    if _faiss_index is None or not _chunks:
        return []

    # Auto-detect if user mentioned a specific document in the query
    if not source_filter:
        unique_sources = set(_chunk_sources)
        q_lower = query.lower()
        for src in unique_sources:
            if src.lower() in q_lower:
                source_filter = src
                break

    embedder = _get_embedder()
    q_vec = embedder.encode([query])
    q_vec = np.array(q_vec, dtype="float32")

    fetch_k = top_k * 5 if source_filter else top_k
    distances, indices = _faiss_index.search(q_vec, fetch_k)
    results = []
    
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(_chunks):
            continue
            
        source = _chunk_sources[idx]
        if source_filter and source_filter.lower() != source.lower():
            continue
            
        results.append({
            "chunk": _chunks[idx],
            "source": source,
            "score": float(dist),
        })
        
        if len(results) >= top_k:
            break
            
    return results


def add_document_text(text: str, source_name: str = "uploaded") -> dict:
    """Add raw text directly to the index (for API uploads)."""
    global _faiss_index, _chunks, _chunk_sources

    new_chunks, new_sources = _chunk_text(text, source_name)
    if not new_chunks:
        return {"status": "empty"}

    # Extend in-memory lists first
    _chunks.extend(new_chunks)
    _chunk_sources.extend(new_sources)

    # Re-fit TF-IDF on the full updated corpus (vocab may grow)
    embedder = _get_embedder()
    embedder.fit(_chunks)
    all_vectors = embedder.encode(_chunks)
    all_vectors = np.array(all_vectors, dtype="float32")

    # Rebuild FAISS index from scratch with new vocabulary
    import faiss
    dim = all_vectors.shape[1]
    new_index = faiss.IndexFlatL2(dim)
    new_index.add(all_vectors)
    _faiss_index = new_index

    # Persist
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(_faiss_index, str(_index_path()))
    with open(_meta_path(), "wb") as f:
        pickle.dump({"chunks": _chunks, "sources": _chunk_sources}, f)

    return {"status": "added", "chunks_added": len(new_chunks), "total_chunks": len(_chunks)}


def index_stats() -> dict:
    if _faiss_index is None:
        load_index()
    return {
        "total_chunks": len(_chunks),
        "unique_sources": len(set(_chunk_sources)),
        "sources": list(set(_chunk_sources)),
        "index_ready": _faiss_index is not None,
    }
