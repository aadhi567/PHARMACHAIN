"""Live end-to-end FastAPI verification for /api/regulatory/* endpoints (Fast Search real models)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import psutil
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    client = TestClient(app)

    h = client.get("/health")
    print(f"GET /health -> {h.status_code} {h.json()}")

    st = client.get("/api/regulatory/status")
    print(f"GET /api/regulatory/status -> {st.status_code} {st.json()}")

    docs = client.get("/api/regulatory/documents")
    print(f"GET /api/regulatory/documents -> {docs.status_code} count={len(docs.json())}")

    # Cold Fast Search (real BGE + FAISS + BM25 + Cross-Encoder)
    t0 = time.perf_counter()
    r1 = client.post(
        "/api/regulatory/ask",
        json={"question": "How should expired medicines be segregated?", "mode": "search", "top_k": 5, "rerank": True},
    )
    wall_cold_ms = (time.perf_counter() - t0) * 1000.0
    b1 = r1.json()
    print(
        f"POST /api/regulatory/ask [search COLD] -> {r1.status_code} wall={wall_cold_ms:.2f}ms "
        f"lat={b1['latency_ms']} status={b1['generation_status']} hits={len(b1['retrieved_passages'])}"
    )

    # Warm Fast Search
    t1 = time.perf_counter()
    r2 = client.post(
        "/api/regulatory/ask",
        json={"question": "Schedule III duties of prescribed authorities", "mode": "search", "top_k": 5, "rerank": True},
    )
    wall_warm_ms = (time.perf_counter() - t1) * 1000.0
    b2 = r2.json()
    print(
        f"POST /api/regulatory/ask [search WARM] -> {r2.status_code} wall={wall_warm_ms:.2f}ms "
        f"lat={b2['latency_ms']} top={b2['retrieved_passages'][0]['document_name']} "
        f"sec={b2['retrieved_passages'][0]['section']} p.{b2['retrieved_passages'][0]['page_start']}"
    )

    print(f"Process RSS after live Fast Search: {rss_mb():.1f} MB")
    st2 = client.get("/api/regulatory/status").json()
    print(
        f"Lazy-load state: embedder={st2['embedding_model_loaded']}, "
        f"reranker={st2['reranker_model_loaded']}, generator={st2['generation_model_loaded']}"
    )


if __name__ == "__main__":
    main()
