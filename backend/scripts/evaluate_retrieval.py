"""Retrieval evaluation script comparing BM25, Dense, and Hybrid (RRF) retrieval.

Schema for data/eval.jsonl (one JSON object per line):
{
  "question": "",
  "gold_answer": "",
  "gold_doc": "",
  "gold_section": "",
  "answerable": true,
  "split": "test",
  "gold_pages": [12],          # optional
  "gold_chunk_ids": ["abc"]    # optional
}

Never fabricates questions or metrics. Handles empty eval datasets gracefully.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.config import PROJECT_ROOT
from app.rag.retriever import HybridRetriever
from app.rag.schemas import RetrievalResult

DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "eval" / "retrieval_eval_report.json"


def load_eval_dataset(eval_path: Path, split: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load manually labelled evaluation records from JSONL."""
    if not eval_path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} in {eval_path} must be a JSON object.")
            if split and item.get("split") != split:
                continue
            records.append(item)
    return records


def is_result_relevant(result: RetrievalResult, example: Dict[str, Any]) -> bool:
    """
    Determine whether a retrieved chunk matches the manually labelled gold target.
    Priority:
      1. gold_chunk_ids (exact chunk ID match if provided and non-empty)
      2. gold_doc + gold_pages (if pages provided)
      3. gold_doc + gold_section (case-insensitive substring match)
      4. gold_doc only (when neither chunk_ids, pages, nor section supplied)
    """
    gold_chunk_ids = example.get("gold_chunk_ids") or []
    if gold_chunk_ids:
        return result.chunk_id in set(gold_chunk_ids)

    gold_doc = (example.get("gold_doc") or "").strip().lower()
    if not gold_doc or result.document_name.strip().lower() != gold_doc:
        return False

    gold_pages = example.get("gold_pages") or []
    if gold_pages:
        page_range = set(range(result.page_start, result.page_end + 1))
        if not page_range.intersection({int(p) for p in gold_pages}):
            return False

    gold_section = (example.get("gold_section") or "").strip().lower()
    if gold_section:
        res_section = (result.section or "").strip().lower()
        return gold_section in res_section or res_section in gold_section

    return True


def compute_ranking_metrics(
    first_relevant_ranks: Sequence[Optional[int]],
    latencies_ms: Sequence[float],
) -> Dict[str, Optional[float]]:
    """
    Compute Recall@1, Recall@5, MRR, and latency statistics (avg, median, P95).
    `first_relevant_ranks` contains the 1-based rank of the first relevant hit per
    answerable question, or None if not found within top-K.
    """
    n = len(first_relevant_ranks)
    if n == 0:
        return {
            "num_evaluated": 0,
            "recall_at_1": None,
            "recall_at_5": None,
            "mrr": None,
            "avg_latency_ms": None,
            "median_latency_ms": None,
            "p95_latency_ms": None,
        }

    hit_at_1 = sum(1 for r in first_relevant_ranks if r is not None and r <= 1)
    hit_at_5 = sum(1 for r in first_relevant_ranks if r is not None and r <= 5)
    rr_sum = sum((1.0 / r) for r in first_relevant_ranks if r is not None and r >= 1)

    if latencies_ms:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        avg_lat = round(float(np.mean(lat_arr)), 2)
        med_lat = round(float(np.median(lat_arr)), 2)
        p95_lat = round(float(np.percentile(lat_arr, 95)), 2)
    else:
        avg_lat = med_lat = p95_lat = None

    return {
        "num_evaluated": n,
        "recall_at_1": round(hit_at_1 / n, 4),
        "recall_at_5": round(hit_at_5 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "avg_latency_ms": avg_lat,
        "median_latency_ms": med_lat,
        "p95_latency_ms": p95_lat,
    }


def evaluate_retriever(
    retriever: HybridRetriever,
    examples: Sequence[Dict[str, Any]],
    modes: Sequence[str] = ("bm25", "dense", "hybrid", "hybrid_reranked"),
    top_k: int = 5,
    reranker=None,
) -> Dict[str, Any]:
    """Run retrieval evaluation across BM25, Dense, Hybrid, and optional Hybrid + Cross-Encoder modes."""
    answerable = [ex for ex in examples if ex.get("answerable", True) is not False and (ex.get("question") or "").strip()]
    unanswerable_count = sum(1 for ex in examples if ex.get("answerable", True) is False)

    report: Dict[str, Any] = {
        "total_examples": len(examples),
        "answerable_evaluated": len(answerable),
        "unanswerable_excluded": unanswerable_count,
        "top_k": top_k,
        "status": "pending_labels" if not answerable else "completed",
        "metrics": {},
    }

    if not answerable:
        for mode in modes:
            report["metrics"][mode] = compute_ranking_metrics([], [])
        return report

    for mode in modes:
        ranks: List[Optional[int]] = []
        latencies: List[float] = []
        for ex in answerable:
            if mode == "hybrid_reranked":
                if reranker is None:
                    from app.rag.reranker import CrossEncoderReranker
                    reranker = CrossEncoderReranker()
                base_resp = retriever.retrieve(ex["question"], mode="hybrid", top_k=max(20, top_k))
                reranked, rr_ms = reranker.rerank(ex["question"], base_resp.results, top_k=top_k)
                latencies.append(base_resp.latency_ms + rr_ms)
                results = reranked
            else:
                resp = retriever.retrieve(ex["question"], mode=mode, top_k=top_k)
                latencies.append(resp.latency_ms)
                results = resp.results
            first_rank: Optional[int] = None
            for r in results:
                if is_result_relevant(r, ex):
                    first_rank = r.rank
                    break
            ranks.append(first_rank)
        report["metrics"][mode] = compute_ranking_metrics(ranks, latencies)

    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate PharmaGuard RAG retrieval.")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--split", type=str, default=None, help="Optional split filter (e.g., test).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    examples = load_eval_dataset(args.eval_file, split=args.split)
    if not examples:
        print(f"No evaluation records found in {args.eval_file}.")
        print("Status: PENDING — add manually labelled examples to data/eval.jsonl before running formal evaluation.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        empty_report = {
            "total_examples": 0,
            "answerable_evaluated": 0,
            "unanswerable_excluded": 0,
            "top_k": args.top_k,
            "status": "pending_labels",
            "metrics": {m: compute_ranking_metrics([], []) for m in ("bm25", "dense", "hybrid", "hybrid_reranked")},
        }
        args.output.write_text(json.dumps(empty_report, indent=2), encoding="utf-8")
        return

    retriever = HybridRetriever()
    retriever.load()
    report = evaluate_retriever(retriever, examples, top_k=args.top_k)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== RETRIEVAL EVALUATION REPORT (top_k={args.top_k}) ===")
    print(f"Total examples: {report['total_examples']} | Answerable: {report['answerable_evaluated']} | Unanswerable excluded: {report['unanswerable_excluded']}")
    header = f"{'Mode':<8} {'R@1':>8} {'R@5':>8} {'MRR':>8} {'Avg(ms)':>9} {'Med(ms)':>9} {'P95(ms)':>9}"
    print(header)
    print("-" * len(header))
    for mode, m in report["metrics"].items():
        if m["num_evaluated"] == 0:
            print(f"{mode:<8} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>9} {'N/A':>9} {'N/A':>9}")
        else:
            print(
                f"{mode:<8} {m['recall_at_1']:>8.4f} {m['recall_at_5']:>8.4f} {m['mrr']:>8.4f} "
                f"{m['avg_latency_ms']:>9.2f} {m['median_latency_ms']:>9.2f} {m['p95_latency_ms']:>9.2f}"
            )
    print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
