"""Export 20 diverse substantive chunks to a CSV helper for manual evaluation labelling.

Does NOT generate any questions or gold answers automatically.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import List

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.config import CHUNKS_OUTPUT_PATH, EVAL_DIR
from app.rag.retriever import load_chunks_jsonl
from app.rag.schemas import DocumentChunk

OUTPUT_CSV = EVAL_DIR / "manual_labelling_20.csv"


def select_diverse_chunks(chunks: List[DocumentChunk], target: int = 20) -> List[DocumentChunk]:
    """Select up to `target` substantive chunks spread evenly across documents and sections."""
    # Prefer substantive chunks between 120 and 380 tokens
    by_doc: dict[str, List[DocumentChunk]] = defaultdict(list)
    for ch in chunks:
        if ch.token_count >= 120:
            by_doc[ch.document_name].append(ch)

    # Round-robin pick spaced evenly across each document
    selected: List[DocumentChunk] = []
    seen_sections: set[tuple[str, str]] = set()
    doc_names = sorted(by_doc.keys())

    # First pass: unique sections across documents
    pointers = {d: 0 for d in doc_names}
    while len(selected) < target:
        added_any = False
        for d in doc_names:
            pool = by_doc[d]
            if not pool:
                continue
            step = max(1, len(pool) // 4)
            idx = pointers[d]
            while idx < len(pool):
                cand = pool[idx]
                idx += step
                sec_key = (d, (cand.section or "").strip().lower())
                if sec_key in seen_sections and idx < len(pool):
                    continue
                seen_sections.add(sec_key)
                selected.append(cand)
                added_any = True
                break
            pointers[d] = idx
            if len(selected) >= target:
                break
        if not added_any:
            break

    # Backfill if needed
    if len(selected) < target:
        selected_ids = {c.chunk_id for c in selected}
        for ch in chunks:
            if ch.chunk_id not in selected_ids and ch.token_count >= 100:
                selected.append(ch)
                selected_ids.add(ch.chunk_id)
                if len(selected) >= target:
                    break

    return selected[:target]


def main() -> None:
    chunks = load_chunks_jsonl(CHUNKS_OUTPUT_PATH)
    picked = select_diverse_chunks(chunks, target=20)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "chunk_id",
                "document_name",
                "document_year",
                "section",
                "page_number",
                "extracted_passage",
                "question",
                "gold_answer",
                "split",
            ]
        )
        for ch in picked:
            page_str = str(ch.page_start) if ch.page_start == ch.page_end else f"{ch.page_start}-{ch.page_end}"
            writer.writerow(
                [
                    ch.chunk_id,
                    ch.document_name,
                    ch.year if ch.year is not None else "",
                    ch.section or "",
                    page_str,
                    ch.text,
                    "",
                    "",
                    "",
                ]
            )

    print(f"Exported {len(picked)} diverse passages to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
