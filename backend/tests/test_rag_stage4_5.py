"""Unit tests for Stage 4 (reranking) and Stage 5 (grounded generation & RAG pipeline).

All tests in this file use mocked models for fast, deterministic CI verification.
Real model integration tests are executed via scripts/smoke_test_stage4_5.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.config import ABSTENTION_TEXT
from app.rag.pipeline import (
    RegulatoryRAGPipeline,
    build_citations_and_context,
    is_evidence_sufficient,
    validate_and_filter_citations,
)
from app.rag.reranker import CrossEncoderReranker
from app.rag.schemas import RAGResponse, RetrievalResponse, RetrievalResult


def _make_passage(rank: int, chunk_id: str, text: str, dense_score: float = 0.8) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        chunk_id=chunk_id,
        document_name="BMW_Rules.pdf",
        document_type="rule",
        section=f"Rule {rank}",
        page_start=rank,
        page_end=rank,
        year=2016,
        text=text,
        token_count=len(text.split()),
        retrieval_mode="hybrid",
        bm25_score=5.0,
        dense_score=dense_score,
        rrf_score=0.03,
        bm25_rank=rank,
        dense_rank=rank,
    )


class MockCrossEncoderModel:
    def __init__(self, scores: List[float]) -> None:
        self._scores = scores
        self.calls = 0

    def predict(self, pairs, show_progress_bar=False):
        self.calls += 1
        return self._scores[: len(pairs)]


class MockRetriever:
    def __init__(self, results: List[RetrievalResult]) -> None:
        self.results = results
        self.is_loaded = True

        class _Emb:
            model_name = "mock-embedder"

        self.embedder = _Emb()

    def load(self) -> None:
        self.is_loaded = True

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 5) -> RetrievalResponse:
        return RetrievalResponse(
            query=query,
            mode=mode,
            top_k=top_k,
            latency_ms=12.5,
            results=self.results[:top_k],
        )


class MockReranker:
    model_name = "mock-cross-encoder"

    def __init__(self, score_override: float = 3.5) -> None:
        self.score_override = score_override

    def rerank(self, query: str, candidates: List[RetrievalResult], top_k: int = 5):
        out = [
            c.model_copy(
                update={
                    "rank": i,
                    "retrieval_mode": "hybrid_reranked",
                    "rerank_score": self.score_override - i * 0.2,
                    "pre_rerank_rank": c.rank,
                }
            )
            for i, c in enumerate(candidates[:top_k], start=1)
        ]
        return out, 8.2


class MockGenerator:
    model_name = "mock-qwen"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, question: str, context_block: str, max_new_tokens=None):
        return self.reply, 250.0


def test_reranking_order_metadata_and_caching() -> None:
    reranker = CrossEncoderReranker(model_name="mock-ce")
    mock_model = MockCrossEncoderModel(scores=[-1.2, 4.5, 0.8])
    reranker._model = mock_model

    cands = [
        _make_passage(1, "c1", "First candidate"),
        _make_passage(2, "c2", "Best candidate"),
        _make_passage(3, "c3", "Middle candidate"),
    ]
    out, lat = reranker.rerank("test query", cands, top_k=2)
    assert lat >= 0.0
    assert [r.chunk_id for r in out] == ["c2", "c3"]
    assert out[0].rank == 1
    assert out[0].pre_rerank_rank == 2
    assert out[0].rerank_score == 4.5
    assert out[0].document_name == "BMW_Rules.pdf"
    assert out[0].bm25_score == 5.0
    # Ensure cached model reused without reloading
    reranker.load()
    assert reranker._model is mock_model


def test_context_construction_and_token_budget() -> None:
    p1 = _make_passage(1, "c1", "word " * 120)
    p2 = _make_passage(2, "c2", "term " * 120)
    context, citations, selected = build_citations_and_context([p1, p2], max_context_tokens=180)
    assert len(selected) == 1
    assert len(citations) == 1
    assert "[1]" in context
    assert "[2]" not in context


def test_citation_validation_and_invalid_rejection() -> None:
    cleaned, valid, invalid = validate_and_filter_citations(
        "Expired medicines go in yellow bags [1]. Unrelated claim [99] and [2].",
        valid_citation_ids={1, 2},
    )
    assert valid == [1, 2]
    assert invalid == [99]
    assert "[99]" not in cleaned
    assert "[1]" in cleaned
    assert "[2]" in cleaned


def test_insufficient_evidence_triggers_abstention() -> None:
    low = [_make_passage(1, "c1", "weak match", dense_score=0.2)]
    assert not is_evidence_sufficient(low, use_reranker=False, min_dense_score=0.45)

    pipeline = RegulatoryRAGPipeline(
        retriever=MockRetriever(low),
        reranker=MockReranker(score_override=-10.0),
        generator=MockGenerator("Should not be called"),
        min_rerank_logit=-6.0,
    )
    resp = pipeline.ask("Unrelated topic", use_reranker=True, generate_answer=True)
    assert resp.abstained is True
    assert resp.answer == ABSTENTION_TEXT
    assert resp.citations == []


def test_empty_query_rejected() -> None:
    pipeline = RegulatoryRAGPipeline(
        retriever=MockRetriever([]),
        reranker=MockReranker(),
        generator=MockGenerator("ok"),
    )
    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_structured_response_and_invalid_citation_stripping() -> None:
    pipeline = RegulatoryRAGPipeline(
        retriever=MockRetriever([_make_passage(1, "c1", "Expired drugs go in yellow bags.")]),
        reranker=MockReranker(score_override=4.0),
        generator=MockGenerator("Expired drugs belong in yellow bags [1] [7]."),
    )
    resp = pipeline.ask("Where do expired drugs go?", use_reranker=True, generate_answer=True)
    assert isinstance(resp, RAGResponse)
    assert resp.abstained is False
    assert resp.invalid_citations_stripped == [7]
    assert "[7]" not in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].citation_id == 1
    assert resp.citations[0].chunk_id == "c1"
    assert resp.latency_ms.total >= 0.0


def test_model_loading_failure_propagates() -> None:
    reranker = CrossEncoderReranker(model_name="nonexistent-org/definitely-missing-model-xyz")
    with pytest.raises(Exception):
        reranker.load()


def test_suppressed_when_missing_citations_or_incomplete() -> None:
    p = _make_passage(1, "c1", "Expired drugs go in yellow bags.")

    # Missing inline citation -> suppressed
    pipe_no_cit = RegulatoryRAGPipeline(
        retriever=MockRetriever([p]),
        reranker=MockReranker(score_override=4.0),
        generator=MockGenerator("Expired drugs belong in yellow bags."),
    )
    r1 = pipe_no_cit.ask("Where do expired drugs go?", use_reranker=True, generate_answer=True)
    assert r1.generation_status == "suppressed_unverified"
    assert r1.answer == ""
    assert r1.warning is not None
    assert len(r1.retrieved_passages) == 1

    # Incomplete sentence (truncated) -> suppressed
    pipe_trunc = RegulatoryRAGPipeline(
        retriever=MockRetriever([p]),
        reranker=MockReranker(score_override=4.0),
        generator=MockGenerator("These vehicles must comply with additional [1]"),
    )
    r2 = pipe_trunc.ask("Transport rules?", use_reranker=True, generate_answer=True)
    assert r2.generation_status == "suppressed_unverified"
    assert r2.answer == ""
    assert r2.warning is not None
