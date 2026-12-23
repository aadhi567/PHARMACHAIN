"""FastAPI endpoint tests for /api/regulatory/* using mocked pipeline where appropriate."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.rag.schemas import CitationItem, LatencyBreakdown, RAGResponse, RetrievalResult

client = TestClient(app)


def _mock_response(mode: str = "search", status: str = "not_requested", answer: str = "") -> RAGResponse:
    passage = RetrievalResult(
        rank=1,
        chunk_id="c1",
        document_name="BMW_Rules.pdf",
        document_type="rule",
        section="Schedule III",
        page_start=21,
        page_end=21,
        year=2016,
        text="Schedule III lists prescribed authorities and duties.",
        token_count=7,
        retrieval_mode="hybrid_reranked",
        bm25_score=4.3,
        dense_score=0.66,
        rrf_score=0.031,
        rerank_score=4.21,
        pre_rerank_rank=3,
    )
    cits = (
        [
            CitationItem(
                citation_id=1,
                document_name="BMW_Rules.pdf",
                document_type="rule",
                section="Schedule III",
                page_range="21",
                year=2016,
                supporting_excerpt=passage.text,
                chunk_id="c1",
            )
        ]
        if status in ("verified", "not_requested")
        else []
    )
    return RAGResponse(
        question="What is Schedule III?",
        answer=answer,
        abstained=(status == "abstained"),
        generation_status=status,
        citations=cits,
        retrieved_passages=[passage],
        retrieval_mode="hybrid_reranked",
        embedding_model="BAAI/bge-small-en-v1.5",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        generation_model="Qwen/Qwen2.5-1.5B-Instruct" if mode == "generate" else None,
        latency_ms=LatencyBreakdown(retrieval=25.0, reranking=1500.0, generation=0.0, total=1525.0),
    )


def test_regulatory_status_endpoint() -> None:
    resp = client.get("/api/regulatory/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ready", "index_missing")
    assert "embedding_model" in body
    assert body["generation_model_loaded"] is False


def test_regulatory_documents_endpoint() -> None:
    resp = client.get("/api/regulatory/documents")
    assert resp.status_code == 200
    docs = resp.json()
    assert isinstance(docs, list)
    if docs:
        assert "document_name" in docs[0]
        assert "indexed_chunks" in docs[0]


def test_regulatory_ask_search_mode_mocked() -> None:
    with patch("app.api.regulatory.get_rag_pipeline") as mock_get:
        mock_get.return_value.ask.return_value = _mock_response(mode="search", status="not_requested")
        resp = client.post(
            "/api/regulatory/ask",
            json={"question": "What is Schedule III?", "mode": "search", "top_k": 5, "rerank": True},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["generation_status"] == "not_requested"
    assert len(body["retrieved_passages"]) == 1
    assert "Verify the cited official documents" in body["disclaimer"]


def test_regulatory_ask_generate_mode_verified_mocked() -> None:
    with patch("app.api.regulatory.get_rag_pipeline") as mock_get:
        mock_get.return_value.ask.return_value = _mock_response(
            mode="generate",
            status="verified",
            answer="Schedule III lists prescribed authorities and duties [1].",
        )
        resp = client.post(
            "/api/regulatory/ask",
            json={"question": "What is Schedule III?", "mode": "generate", "top_k": 5, "rerank": True},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["generation_status"] == "verified"
    assert "[1]" in body["answer"]
    assert len(body["citations"]) == 1


def test_regulatory_ask_validation_errors() -> None:
    # Too short
    resp = client.post("/api/regulatory/ask", json={"question": " ", "mode": "search"})
    assert resp.status_code in (400, 422)

    # Invalid mode
    resp2 = client.post("/api/regulatory/ask", json={"question": "expired drugs", "mode": "invalid"})
    assert resp2.status_code == 422

    # top_k out of range
    resp3 = client.post("/api/regulatory/ask", json={"question": "expired drugs", "top_k": 99})
    assert resp3.status_code == 422


def test_regulatory_ask_missing_index_and_model_failure() -> None:
    with patch("app.api.regulatory.get_rag_pipeline") as mock_get:
        mock_get.return_value.ask.side_effect = FileNotFoundError("Missing index")
        resp = client.post("/api/regulatory/ask", json={"question": "expired drugs", "mode": "search"})
    assert resp.status_code == 503

    with patch("app.api.regulatory.get_rag_pipeline") as mock_get:
        mock_get.return_value.ask.side_effect = RuntimeError("OOM loading model")
        resp2 = client.post("/api/regulatory/ask", json={"question": "expired drugs", "mode": "generate"})
    assert resp2.status_code == 500
