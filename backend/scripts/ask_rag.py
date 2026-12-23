"""CLI script to execute the end-to-end PharmaGuard RAG pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.pipeline import RegulatoryRAGPipeline


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Ask PharmaGuard Regulatory RAG assistant.")
    parser.add_argument("--query", required=True, help="Regulatory question to ask.")
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranking.")
    parser.add_argument("--no-generate", action="store_true", help="Skip LLM generation (retrieval/rerank only).")
    parser.add_argument("--top-k", type=int, default=5, help="Number of final passages to keep.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    args = parser.parse_args()

    pipeline = RegulatoryRAGPipeline()
    resp = pipeline.ask(
        question=args.query,
        use_reranker=not args.no_rerank,
        generate_answer=not args.no_generate,
        top_k=args.top_k,
    )

    if args.json:
        print(json.dumps(resp.model_dump(), indent=2, ensure_ascii=False))
        return

    print(f"\nQuestion: {resp.question}")
    print(f"Mode: {resp.retrieval_mode} | Abstained: {resp.abstained}")
    print(
        f"Latency (ms): retrieval={resp.latency_ms.retrieval:.2f}, "
        f"reranking={resp.latency_ms.reranking:.2f}, "
        f"generation={resp.latency_ms.generation:.2f}, "
        f"total={resp.latency_ms.total:.2f}"
    )

    if resp.answer:
        print("\n=== ANSWER ===")
        print(resp.answer)

    if resp.citations:
        print("\n=== CITATIONS ===")
        for c in resp.citations:
            print(
                f"[{c.citation_id}] {c.document_name} | sec={c.section or 'N/A'} | "
                f"p.{c.page_range} | yr={c.year} | chunk={c.chunk_id}"
            )

    print("\n=== RETRIEVED PASSAGES ===")
    for p in resp.retrieved_passages:
        rerank_info = f" | rerank={p.rerank_score:.4f} (was r{p.pre_rerank_rank})" if p.rerank_score is not None else ""
        print(
            f"  #{p.rank} {p.document_name} | sec={p.section or 'N/A'} | p.{p.page_start}-{p.page_end}"
            f" | RRF={p.rrf_score}{rerank_info}"
        )


if __name__ == "__main__":
    main()
