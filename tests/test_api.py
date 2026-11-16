from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app, get_pipeline

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
client = TestClient(app)


def setup_module():
    get_pipeline.cache_clear()
    files = [("files", (p.name, p.read_bytes(), "text/markdown")) for p in DOCS.glob("*.md")]
    r = client.post("/ingest", files=files)
    assert r.status_code == 200 and r.json()["total_chunks"] > 0


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_answer_is_cited_and_grounded():
    body = client.post("/ask", json={"question": "What is the meal reimbursement limit during business travel?"}).json()
    assert body["grounded"] is True
    assert body["citations"][0]["source"] == "expense_policy.md"
    assert "$75" in body["answer"] and "[1]" in body["answer"]


def test_rejects_bad_input():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ingest", files=[("files", ("x.png", b"1", "image/png"))]).status_code == 415
