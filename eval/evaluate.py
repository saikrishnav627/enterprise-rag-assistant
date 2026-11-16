"""Offline evaluation: retrieval hit rate, MRR, and answer faithfulness on a small benchmark set.

Run:  python -m eval.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.rag import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent


def run(settings: Settings | None = None) -> dict:
    rag = RAGPipeline(settings or Settings())
    for doc in sorted((ROOT / "data" / "sample_docs").glob("*")):
        rag.ingest(doc.name, doc.read_bytes())

    cases = json.loads((ROOT / "eval" / "questions.json").read_text())
    hits, rr, faithful = 0, 0.0, 0
    for c in cases:
        retrieved = rag.retrieve(c["question"])
        sources = [h.chunk.source for h in retrieved]
        if c["expected_source"] in sources:
            hits += 1
            rr += 1 / (sources.index(c["expected_source"]) + 1)
        answer = rag.ask(c["question"]).answer
        # Faithfulness proxy: the expected fact appears in the answer AND in a retrieved passage
        if c["expected_phrase"].lower() in answer.lower() and any(
            c["expected_phrase"].lower() in h.chunk.text.lower() for h in retrieved
        ):
            faithful += 1

    n = len(cases)
    report = {"cases": n, "hit_rate@k": round(hits / n, 3), "mrr": round(rr / n, 3),
              "faithfulness": round(faithful / n, 3)}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
