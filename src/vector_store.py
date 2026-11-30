"""
In-memory vector store for the RAAPID RAG service.

BACKEND SELECTION (auto-detected at startup):
  1. sentence-transformers (preferred): uses all-MiniLM-L6-v2, a 90MB model that
     encodes text to 384-dimensional dense vectors via transformer architecture.
     Downloads automatically on first run. Best semantic similarity.
  2. TF-IDF + cosine similarity (fallback): uses scikit-learn, no download needed.
     Works well for keyword-heavy clinical text. Lower semantic coverage but
     sufficient for demonstrating the pipeline.

Set EMBEDDING_BACKEND=tfidf in .env to force the TF-IDF backend.

PRODUCTION NOTE:
  For production at RAAPID scale (thousands of documents), replace this in-memory
  store with a managed vector DB (Pinecone, Weaviate, pgvector). The interface
  (index_chunks / search) stays the same — only the backend changes.
"""
from __future__ import annotations
import os
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .chunker import Chunk


def _cosine_similarity_matrix(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a query vector and a matrix of document vectors."""
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    doc_norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True) + 1e-10
    doc_normalized = doc_matrix / doc_norms
    return doc_normalized @ query_norm


class SentenceTransformerStore:
    """
    Vector store backed by sentence-transformers (all-MiniLM-L6-v2).
    384-dimensional dense vectors, cosine similarity.
    """

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        model_name = "all-MiniLM-L6-v2"
        print(f"  Loading sentence-transformer model '{model_name}'...", flush=True)
        self.model = SentenceTransformer(model_name)
        self._chunks: list["Chunk"] = []
        self._embeddings: np.ndarray | None = None

    def index_chunks(self, chunks: list["Chunk"]) -> None:
        """Embed all chunks and store in-memory."""
        self._chunks = chunks
        texts = [c.text for c in chunks]
        self._embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def search(self, query: str, top_k: int = 5, threshold: float = 0.25) -> list["Chunk"]:
        """Return top_k chunks above similarity threshold, with .score set."""
        if not self._chunks or self._embeddings is None:
            return []

        q_vec = self.model.encode([query], convert_to_numpy=True)[0]
        scores = _cosine_similarity_matrix(q_vec, self._embeddings)

        # Get top_k indices sorted by descending score
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= threshold:
                chunk = self._chunks[idx]
                chunk.score = score
                results.append(chunk)

        return results


class TFIDFStore:
    """
    Pure-NumPy TF-IDF vector store (no scikit-learn / scipy required).
    Unigram TF-IDF with sublinear TF scaling, cosine similarity.
    """

    # Common English stop words (small set, avoids sklearn dependency)
    _STOP_WORDS = {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "shall",
        "not", "no", "nor", "so", "yet", "both", "either", "this", "that",
        "these", "those", "it", "its", "as", "if", "than", "then", "each",
        "all", "any", "both", "few", "more", "most", "other", "some",
        "such", "only", "own", "same", "too", "very", "just", "also",
    }

    def __init__(self):
        self._chunks: list["Chunk"] = []
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._tfidf_matrix: np.ndarray | None = None  # shape (n_chunks, vocab_size)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace + punctuation tokenizer, lowercase."""
        import re
        tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())
        return [t for t in tokens if t not in TFIDFStore._STOP_WORDS and len(t) > 1]

    def _build_vocab(self, all_texts: list[str]) -> dict[str, int]:
        vocab: dict[str, int] = {}
        for text in all_texts:
            for tok in self._tokenize(text):
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        return vocab

    def _vectorize(self, text: str) -> np.ndarray:
        """Return a TF (sublinear) vector for the text."""
        tokens = self._tokenize(text)
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        for tok in tokens:
            idx = self._vocab.get(tok)
            if idx is not None:
                vec[idx] += 1.0
        # Sublinear TF: replace tf with 1 + log(tf) for non-zero entries
        mask = vec > 0
        vec[mask] = 1.0 + np.log(vec[mask])
        return vec

    def index_chunks(self, chunks: list["Chunk"]) -> None:
        self._chunks = chunks
        texts = [c.text for c in chunks]
        self._vocab = self._build_vocab(texts)

        # Build TF matrix
        tf_matrix = np.array([self._vectorize(t) for t in texts], dtype=np.float32)

        # Compute IDF: log((1+n) / (1+df)) + 1
        n = len(texts)
        df = (tf_matrix > 0).sum(axis=0).astype(np.float32)  # shape (vocab,)
        self._idf = np.log((1.0 + n) / (1.0 + df)) + 1.0

        # TF-IDF = TF * IDF
        self._tfidf_matrix = tf_matrix * self._idf[np.newaxis, :]

    def search(self, query: str, top_k: int = 5, threshold: float = 0.12) -> list["Chunk"]:
        """
        TF-IDF cosine similarity threshold.
        0.12 empirically separates in-corpus queries (scores 0.15–0.35)
        from out-of-corpus queries that have only spurious lexical overlap (scores 0.05–0.10).
        """
        if not self._chunks or self._tfidf_matrix is None:
            return []

        q_vec = self._vectorize(query) * self._idf
        scores = _cosine_similarity_matrix(q_vec, self._tfidf_matrix)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= threshold:
                chunk = self._chunks[idx]
                chunk.score = score
                results.append(chunk)

        return results


class VectorStore:
    """
    Unified vector store interface.
    Auto-selects between sentence-transformers and TF-IDF based on availability
    and the EMBEDDING_BACKEND environment variable.
    """

    def __init__(self):
        backend_preference = os.getenv("EMBEDDING_BACKEND", "auto").lower()
        self._store = None
        self._backend_name = None

        if backend_preference in ("auto", "sentence-transformers"):
            try:
                self._store = SentenceTransformerStore()
                self._backend_name = "sentence-transformers"
                print("  [OK] Embedding backend: sentence-transformers (all-MiniLM-L6-v2)")
            except Exception as exc:
                print(f"  [WARN] sentence-transformers failed ({exc}), falling back to TF-IDF")
                self._store = TFIDFStore()
                self._backend_name = "tfidf"
                print("  [OK] Embedding backend: TF-IDF (pure-numpy)")
        else:
            self._store = TFIDFStore()
            self._backend_name = "tfidf"
            print("  [OK] Embedding backend: TF-IDF (pure-numpy, forced by env)")

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def index_chunks(self, chunks: list["Chunk"]) -> None:
        """Index all chunks into the vector store."""
        self._store.index_chunks(chunks)

    def search(self, query: str, top_k: int = 5, threshold: float | None = None) -> list["Chunk"]:
        """
        Search for the most relevant chunks.

        Args:
            query:     Natural language query string.
            top_k:     Maximum number of results to return.
            threshold: Minimum similarity score. If None, uses backend default
                       (0.25 for sentence-transformers, 0.05 for TF-IDF).
        """
        if threshold is None:
            threshold = 0.25 if self._backend_name == "sentence-transformers" else 0.12
        return self._store.search(query, top_k=top_k, threshold=threshold)
