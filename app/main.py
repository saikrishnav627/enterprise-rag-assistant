"""FastAPI service for the knowledge assistant."""
from __future__ import annotations

import logging
from dataclasses import asdict
from functools import lru_cache

from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .config import settings
from .rag import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag-api")

app = FastAPI(title="Enterprise RAG Knowledge Assistant", version="1.0.0")


SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


@lru_cache
def get_pipeline() -> RAGPipeline:
    rag = RAGPipeline(settings)
    if settings.autoload_samples and rag.store.count() == 0 and SAMPLE_DOCS.exists():
        for doc in sorted(SAMPLE_DOCS.glob("*.md")):
            rag.ingest(doc.name, doc.read_bytes())
        log.info("autoloaded sample docs: %d chunks", rag.store.count())
    return rag


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=20)


@app.get("/health")
def health(rag: RAGPipeline = Depends(get_pipeline)):
    return {"status": "ok", "chunks_indexed": rag.store.count()}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...), rag: RAGPipeline = Depends(get_pipeline)):
    results = []
    for f in files:
        try:
            n = rag.ingest(f.filename, await f.read())
        except ValueError as e:
            raise HTTPException(status_code=415, detail=str(e))
        log.info("ingested file=%s chunks=%d", f.filename, n)
        results.append({"file": f.filename, "chunks": n})
    return {"ingested": results, "total_chunks": rag.store.count()}


@app.post("/ask")
def ask(req: AskRequest, rag: RAGPipeline = Depends(get_pipeline)):
    ans = rag.ask(req.question, req.top_k)
    log.info("ask grounded=%s citations=%d latency_ms=%d", ans.grounded, len(ans.citations), ans.latency_ms)
    return asdict(ans)


@app.get("/sources")
def sources(rag: RAGPipeline = Depends(get_pipeline)):
    return {"sources": rag.store.sources()}
