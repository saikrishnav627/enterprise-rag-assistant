Enterprise RAG-Based Knowledge Assistant
A Retrieval-Augmented Generation (RAG) service that answers questions over a company knowledge base and cites the exact passages each answer comes from. It refuses to answer when the documents don't contain the answer.
🚀 Live demo
https://enterprise-rag-assistant-jcp9.onrender.com (free hosting: the first visit after a quiet period can take up to a minute to wake up)
Try it in 30 seconds: open the link → click POST /ask → Try it out → paste the question below → Execute.
```json
{"question": "How fast must a Severity 1 incident be acknowledged?"}
```
You'll get a cited answer from the sample company policies ("within 15 minutes [1]"). Other questions to try: "What is the meal reimbursement limit during business travel?", "How often do passwords expire?"
Stack: Python · LangChain · Hugging Face (sentence-transformers) · Pinecone · FastAPI · Docker · GitHub Actions
```
            ┌─────────── /ingest ───────────┐                ┌──────────── /ask ────────────┐
 .md/.txt/.pdf → load → section-aware chunking → embed → Pinecone ← embed question → top-k → score filter
                                                                                            │
                                                         cited answer ← LLM (grounded prompt)┘
```
Features
Ingestion of Markdown, text and PDF files through a REST endpoint
Semantic chunking: splits by heading first, then by paragraph/sentence with overlap, so a chunk never mixes two topics
Vector search with Hugging Face embeddings on Pinecone (falls back to an in-memory index for local dev)
Citation-backed answers: every claim is tied to a numbered source passage
Retrieval grounding: low-similarity matches are dropped, and the model is told to say "I couldn't find this" instead of guessing
Evaluation pipeline: hit rate@k, MRR and an answer-faithfulness check on a benchmark set, run in CI as a quality gate
Request validation, structured logging, latency reporting, Docker image and CI workflow
Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # lightweight: runs with no API keys
pip install -r requirements-full.txt                   # optional: Hugging Face embeddings + Pinecone
cp .env.example .env                                   # add OPENAI_API_KEY / PINECONE_API_KEY if you have them
uvicorn app.main:app --reload
```
Open http://localhost:8000/docs and try it:
```bash
curl -F "files=@data/sample_docs/expense_policy.md" -F "files=@data/sample_docs/it_support.md" http://localhost:8000/ingest
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How fast must a Severity 1 incident be acknowledged?"}'
```
Example response:
```json
{
  "answer": "A Severity 1 incident must be acknowledged within 15 minutes [1].",
  "citations": [{"id": 1, "source": "it_support.md", "section": "Incident Severity", "score": 0.71, "snippet": "A Severity 1 incident is a full outage..."}],
  "grounded": true,
  "latency_ms": 412
}
```
Without API keys the app still runs: it loads the sample policy documents at startup, uses the in-memory index, and returns the best-matching passage as an extractive answer.
Evaluation
```bash
python -m eval.evaluate
```
Reports `hit_rate@k`, `mrr` and `faithfulness` on `eval/questions.json`. CI fails if quality drops below the thresholds in `tests/test_eval.py`.
Deployment
The live demo runs on Render's free tier from this repo's Dockerfile, with no API keys: it uses the lightweight install, loads the sample documents at startup, and serves the interactive API docs at `/docs`. The free tier sleeps when idle, so the first request can take up to a minute.
Docker
```bash
docker build -t rag-assistant .
docker run -p 8000:8000 --env-file .env rag-assistant
```
Project structure
```
app/
  config.py       settings from environment variables
  ingest.py       loaders + section-aware chunking
  embeddings.py   Hugging Face / offline hashing embedders
  vectorstore.py  Pinecone and in-memory stores
  llm.py          grounded prompt + generators
  rag.py          the pipeline (ingest, retrieve, ask)
  main.py         FastAPI endpoints
eval/             benchmark questions + evaluation script
tests/            unit, API and quality-gate tests
```
Roadmap
Hybrid search (BM25 + vectors) and cross-encoder reranking
LLM-as-judge faithfulness scoring with RAGAS
Streaming responses and a small chat UI
