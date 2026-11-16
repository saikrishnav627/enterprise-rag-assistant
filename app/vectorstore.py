"""Vector stores: Pinecone in production, an in-memory cosine store for local dev and tests."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ingest import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float


class InMemoryStore:
    def __init__(self):
        self._chunks: list[Chunk] = []
        self._vecs: np.ndarray | None = None

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        existing = {c.id for c in self._chunks}
        keep = [i for i, c in enumerate(chunks) if c.id not in existing]
        if not keep:
            return
        self._chunks.extend(chunks[i] for i in keep)
        new = vectors[keep]
        self._vecs = new if self._vecs is None else np.vstack([self._vecs, new])

    def query(self, vector: np.ndarray, top_k: int) -> list[Hit]:
        if self._vecs is None:
            return []
        scores = self._vecs @ vector
        order = np.argsort(-scores)[:top_k]
        return [Hit(self._chunks[i], float(scores[i])) for i in order]

    def count(self) -> int:
        return len(self._chunks)

    def sources(self) -> list[str]:
        return sorted({c.source for c in self._chunks})


class PineconeStore:
    def __init__(self, api_key: str, index_name: str, dim: int):
        from pinecone import Pinecone, ServerlessSpec

        pc = Pinecone(api_key=api_key)
        if index_name not in pc.list_indexes().names():
            pc.create_index(index_name, dimension=dim, metric="cosine",
                            spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        self.index = pc.Index(index_name)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        items = [
            {"id": c.id, "values": v.tolist(),
             "metadata": {"text": c.text, "source": c.source, "chunk_index": c.chunk_index, "section": c.section}}
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(items), 100):
            self.index.upsert(vectors=items[i:i + 100])

    def query(self, vector: np.ndarray, top_k: int) -> list[Hit]:
        res = self.index.query(vector=vector.tolist(), top_k=top_k, include_metadata=True)
        hits = []
        for m in res["matches"]:
            md = m["metadata"]
            hits.append(Hit(Chunk(m["id"], md["text"], md["source"], int(md["chunk_index"]), md.get("section", "")),
                            float(m["score"])))
        return hits

    def count(self) -> int:
        return int(self.index.describe_index_stats().get("total_vector_count", 0))

    def sources(self) -> list[str]:
        return []
