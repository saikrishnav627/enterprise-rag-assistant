"""RAG pipeline: ingest -> chunk -> embed -> index, and retrieve -> ground -> generate."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .config import Settings
from .embeddings import get_embedder
from .ingest import chunk_document, load_text
from .llm import NO_ANSWER, get_generator
from .vectorstore import Hit, InMemoryStore, PineconeStore


@dataclass
class Citation:
    id: int
    source: str
    section: str
    score: float
    snippet: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    grounded: bool
    latency_ms: int


class RAGPipeline:
    def __init__(self, settings: Settings, embedder=None, store=None, generator=None):
        self.s = settings
        self.embedder = embedder or get_embedder(settings.embedding_backend, settings.embedding_model)
        if store is not None:
            self.store = store
        elif settings.pinecone_api_key:
            self.store = PineconeStore(settings.pinecone_api_key, settings.pinecone_index, self.embedder.dim)
        else:
            self.store = InMemoryStore()
        self.generator = generator or get_generator(settings.openai_api_key, settings.llm_model)

    def ingest(self, filename: str, data: bytes) -> int:
        text = load_text(filename, data)
        chunks = chunk_document(text, filename, self.s.chunk_size, self.s.chunk_overlap)
        if chunks:
            self.store.upsert(chunks, self.embedder.embed([c.text for c in chunks]))
        return len(chunks)

    def retrieve(self, question: str, top_k: int | None = None) -> list[Hit]:
        qv = self.embedder.embed([question])[0]
        hits = self.store.query(qv, top_k or self.s.top_k)
        # Retrieval grounding: drop weak matches so the LLM is never asked to answer from noise
        return [h for h in hits if h.score >= self.s.min_score]

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        start = time.perf_counter()
        hits = self.retrieve(question, top_k)
        text = self.generator.answer(question, hits) if hits else NO_ANSWER
        citations = [
            Citation(i, h.chunk.source, h.chunk.section, round(h.score, 4), h.chunk.text[:240])
            for i, h in enumerate(hits, 1)
        ]
        return Answer(text, citations, grounded=bool(hits) and text != NO_ANSWER,
                      latency_ms=int((time.perf_counter() - start) * 1000))
