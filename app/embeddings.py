"""Embedding backends: Hugging Face sentence-transformers, or an offline hashing embedder."""
from __future__ import annotations

import hashlib
import re

import numpy as np


class HashingEmbedder:
    """Deterministic bag-of-words embedder. No model download, used for tests and CI."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim))


class HuggingFaceEmbedder:
    """Sentence-transformers model from the Hugging Face Hub (normalized vectors)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(backend: str, model_name: str):
    if backend == "hashing":
        return HashingEmbedder()
    try:
        return HuggingFaceEmbedder(model_name)
    except ImportError:
        # Lightweight deployments (e.g. a free cloud tier) skip sentence-transformers
        import logging
        logging.getLogger("rag-api").warning(
            "sentence-transformers not installed; using the offline hashing embedder. "
            "Install requirements-full.txt for Hugging Face embeddings.")
        return HashingEmbedder()
