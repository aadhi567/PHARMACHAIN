"""CLI script to query the Stage 2 hybrid retrieval indexes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.retriever import HybridRetriever


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Search PharmaGuard regulatory RAG index.")
    parser.add_argument("--query", required=True, help="Search query text.")
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid"],
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    args = parser.parse_args()

    retriever = HybridRetriever()
    retriever.load()
    resp = retriever.retrieve(query=args.query, mode=args.mode, top_k=args.top_k)

    print(f"\nQuery: {resp.query!r} | Mode: {resp.mode} | Latency: {resp.latency_ms:.2f} ms")
    print("-" * 80)
    for r in resp.results:
        scores = []
        if r.rrf_score is not None:
            scores.append(f"RRF={r.rrf_score:.6f}")
        if r.dense_score is not None:
            scores.append(f"dense={r.dense_score:.4f} (r{r.dense_rank})")
        if r.bm25_score is not None:
            scores.append(f"bm25={r.bm25_score:.4f} (r{r.bm25_rank})")
        snippet = r.text.replace("\n", " ").strip()[:220]
        print(
            f"[{r.rank}] {r.document_name} | sec={r.section or 'N/A'} | "
            f"p.{r.page_start}-{r.page_end} | year={r.year} | {' | '.join(scores)}"
        )
        print(f"    {snippet}...")


if __name__ == "__main__":
    main()
