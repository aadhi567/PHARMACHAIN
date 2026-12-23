"""Unit tests for Stage 3 retrieval evaluation metrics using synthetic non-regulatory fixtures."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
BACKEND_DIR = Path(__file__).resolve().parents[1]
for p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate_retrieval import (
    compute_ranking_metrics,
    evaluate_retriever,
    is_result_relevant,
    load_eval_dataset,
)
from app.rag.schemas import RetrievalResponse, RetrievalResult


def _make_result(rank: int, chunk_id: str, doc: str, section: str, p_start: int, p_end: int) -> RetrievalResult:
    return RetrievalResult(
        rank=rank,
        chunk_id=chunk_id,
        document_name=doc,
        document_type="synthetic",
        section=section,
        page_start=p_start,
        page_end=p_end,
        year=2024,
        text="Synthetic non-regulatory test passage.",
        token_count=5,
        retrieval_mode="hybrid",
        rrf_score=0.03,
    )


class FakeRetriever:
    """Returns canned synthetic rankings for deterministic metric testing."""

    def __init__(self, responses: dict[tuple[str, str], List[RetrievalResult]]) -> None:
        self._responses = responses

    def retrieve(self, query: str, mode: str = "hybrid", top_k: int = 5) -> RetrievalResponse:
        res = self._responses.get((mode, query), [])[:top_k]
        return RetrievalResponse(query=query, mode=mode, top_k=top_k, latency_ms=10.0, results=res)


def test_compute_ranking_metrics_exact_values() -> None:
    # Ranks: Q1=1 (RR=1.0), Q2=2 (RR=0.5), Q3=5 (RR=0.2), Q4=None (RR=0.0)
    metrics = compute_ranking_metrics(
        first_relevant_ranks=[1, 2, 5, None],
        latencies_ms=[10.0, 20.0, 30.0, 100.0],
    )
    assert metrics["num_evaluated"] == 4
    assert metrics["recall_at_1"] == 0.25
    assert metrics["recall_at_5"] == 0.75
    assert metrics["mrr"] == round((1.0 + 0.5 + 0.2 + 0.0) / 4.0, 4)
    assert metrics["avg_latency_ms"] == 40.0
    assert metrics["median_latency_ms"] == 25.0
    assert metrics["p95_latency_ms"] == round(float(np.percentile([10.0, 20.0, 30.0, 100.0], 95)), 2)


def test_empty_dataset_handled_gracefully(tmp_path: Path) -> None:
    empty_file = tmp_path / "eval.jsonl"
    empty_file.write_text("", encoding="utf-8")
    assert load_eval_dataset(empty_file) == []

    report = evaluate_retriever(FakeRetriever({}), [])
    assert report["status"] == "pending_labels"
    assert report["answerable_evaluated"] == 0
    assert report["unanswerable_excluded"] == 0
    for mode in ("bm25", "dense", "hybrid"):
        assert report["metrics"][mode]["recall_at_1"] is None
        assert report["metrics"][mode]["mrr"] is None


def test_relevance_matching_rules() -> None:
    r = _make_result(1, "ch_42", "manual_a.pdf", "Chapter 3 - Safety", 10, 11)
    assert is_result_relevant(r, {"gold_doc": "manual_a.pdf", "gold_section": "Chapter 3"})
    assert not is_result_relevant(r, {"gold_doc": "manual_b.pdf", "gold_section": "Chapter 3"})
    assert is_result_relevant(r, {"gold_doc": "manual_a.pdf", "gold_pages": [11]})
    assert not is_result_relevant(r, {"gold_doc": "manual_a.pdf", "gold_pages": [15]})
    assert is_result_relevant(r, {"gold_chunk_ids": ["ch_42"]})
    assert not is_result_relevant(r, {"gold_chunk_ids": ["ch_99"]})


def test_unanswerable_questions_excluded_from_recall_and_mrr() -> None:
    examples = [
        {"question": "q1", "gold_doc": "doc_a.pdf", "gold_section": "Sec 1", "answerable": True},
        {"question": "q2", "gold_doc": "doc_a.pdf", "gold_section": "Sec 2", "answerable": True},
        {"question": "q_unans", "gold_doc": "", "gold_section": "", "answerable": False},
    ]
    fake = FakeRetriever(
        {
            ("hybrid", "q1"): [_make_result(1, "x1", "doc_a.pdf", "Sec 1", 1, 1)],
            ("hybrid", "q2"): [
                _make_result(1, "x2", "doc_b.pdf", "Other", 1, 1),
                _make_result(2, "x3", "doc_a.pdf", "Sec 2", 2, 2),
            ],
        }
    )
    report = evaluate_retriever(fake, examples, modes=("hybrid",), top_k=5)
    assert report["total_examples"] == 3
    assert report["answerable_evaluated"] == 2
    assert report["unanswerable_excluded"] == 1
    assert report["metrics"]["hybrid"]["recall_at_1"] == 0.5
    assert report["metrics"]["hybrid"]["recall_at_5"] == 1.0
    assert report["metrics"]["hybrid"]["mrr"] == 0.75
