"""Run Stage 2 diagnostic smoke tests and report latency + top-3 results per mode."""

from __future__ import annotations

import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.retriever import HybridRetriever


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    queries = [
        "expired medicines",
        "disposal of unused drugs",
        "Schedule III",
        "biomedical waste segregation",
        "responsibilities of manufacturers",
    ]

    retriever = HybridRetriever()
    t_load = time.perf_counter()
    retriever.load()
    load_ms = (time.perf_counter() - t_load) * 1000.0

    # Cold start includes lazy model loading from local HF cache
    t_cold = time.perf_counter()
    retriever.retrieve("expired medicines", mode="hybrid", top_k=3)
    cold_ms = (time.perf_counter() - t_cold) * 1000.0

    print(f"INDEX_RELOAD_MS={load_ms:.2f}")
    print(f"COLD_START_HYBRID_MS={cold_ms:.2f}")

    latencies: dict[str, list[float]] = {"bm25": [], "dense": [], "hybrid": []}

    for q in queries:
        print(f"\n==================== QUERY: {q!r} ====================")
        for mode in ("bm25", "dense", "hybrid"):
            resp = retriever.retrieve(q, mode=mode, top_k=3)
            latencies[mode].append(resp.latency_ms)
            print(f"-- Mode: {mode} | latency={resp.latency_ms:.2f} ms --")
            for r in resp.results:
                sc = []
                if r.rrf_score is not None:
                    sc.append(f"RRF={r.rrf_score:.6f}")
                if r.bm25_score is not None:
                    sc.append(f"BM25={r.bm25_score:.3f}(r{r.bm25_rank})")
                if r.dense_score is not None:
                    sc.append(f"Dense={r.dense_score:.4f}(r{r.dense_rank})")
                snip = " ".join(r.text.split())[:140]
                print(
                    f"  {r.rank}. {r.document_name} | sec={r.section} | "
                    f"p.{r.page_start}-{r.page_end} | yr={r.year} | {', '.join(sc)}"
                )
                print(f'     "{snip}..."')

    print("\n=== WARM AVG LATENCY (ms) ===")
    for m, vals in latencies.items():
        avg = sum(vals) / len(vals)
        print(f"{m}: {avg:.2f} ms (runs={[round(v, 2) for v in vals]})")


if __name__ == "__main__":
    main()
