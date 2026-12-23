"""Real-model integration smoke test for Stage 4 (Cross-Encoder Reranking) and Stage 5 (Qwen2.5-1.5B-Instruct)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import psutil

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.pipeline import RegulatoryRAGPipeline


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Initial process RSS: {rss_mb():.1f} MB")
    pipeline = RegulatoryRAGPipeline()
    pipeline.retriever.load()
    print(f"After index load RSS: {rss_mb():.1f} MB")

    queries = [
        "expired medicines",
        "disposal of unused drugs",
        "Schedule III",
        "biomedical waste segregation",
        "responsibilities of manufacturers",
    ]

    # PART A: Real Cross-Encoder Reranking Comparison (no LLM yet)
    print("\n================ PART A: RERANKING COMPARISON ================")
    rerank_latencies = []
    for i, q in enumerate(queries):
        resp = pipeline.ask(q, use_reranker=True, generate_answer=False, top_k=3)
        rerank_latencies.append(resp.latency_ms.reranking)
        tag = " (cold)" if i == 0 else " (warm)"
        print(f"\nQuery: {q!r} | retrieval={resp.latency_ms.retrieval:.2f}ms | rerank={resp.latency_ms.reranking:.2f}ms{tag}")
        for p in resp.retrieved_passages:
            delta = (p.pre_rerank_rank - p.rank) if p.pre_rerank_rank is not None else 0
            print(
                f"  #{p.rank} (was r{p.pre_rerank_rank}, Δ={delta:+d}) | "
                f"{p.document_name} | sec={p.section or 'N/A'} | p.{p.page_start}-{p.page_end} | "
                f"RRF={p.rrf_score} | CE_logit={p.rerank_score:.4f}"
            )

    print(f"\nCross-Encoder model: {pipeline.reranker.model_name}")
    print(f"Cross-Encoder revision: {pipeline.reranker.model_revision}")
    print(f"After Cross-Encoder RSS: {rss_mb():.1f} MB")
    if len(rerank_latencies) > 1:
        warm_rr = rerank_latencies[1:]
        print(f"Warm avg rerank latency: {sum(warm_rr)/len(warm_rr):.2f} ms")

    # PART B: Real Qwen2.5-1.5B-Instruct Grounded Generation (cold + warm)
    print("\n================ PART B: REAL LLM GENERATION ================")
    gen_queries = [
        "How should expired medicines be segregated and disposed of?",
        "What is Schedule III in the Bio-Medical Waste Management Rules?",
    ]
    for i, q in enumerate(gen_queries):
        tag = "COLD" if i == 0 else "WARM"
        print(f"\n--- [{tag}] Question: {q} ---")
        resp = pipeline.ask(q, use_reranker=True, generate_answer=True, top_k=4)
        print(f"Abstained: {resp.abstained} | Invalid citations stripped: {resp.invalid_citations_stripped}")
        print(
            f"Latency (ms): retrieval={resp.latency_ms.retrieval:.2f}, "
            f"reranking={resp.latency_ms.reranking:.2f}, "
            f"generation={resp.latency_ms.generation:.2f}, "
            f"total={resp.latency_ms.total:.2f}"
        )
        print(f"Answer:\n{resp.answer}\n")
        print("Citations:")
        for c in resp.citations:
            print(f"  [{c.citation_id}] {c.document_name} | sec={c.section or 'N/A'} | p.{c.page_range} | yr={c.year} | chunk={c.chunk_id}")

    print(f"\nGeneration model: {pipeline.generator.model_name}")
    print(f"Generation revision: {pipeline.generator.model_revision}")
    print(f"Generation dtype: {pipeline.generator.dtype_used}")
    print(f"Final process RSS: {rss_mb():.1f} MB")
    vm = psutil.virtual_memory()
    print(f"System RAM after run: used={vm.used/1e9:.2f}GB avail={vm.available/1e9:.2f}GB ({vm.percent}%)")


if __name__ == "__main__":
    main()
