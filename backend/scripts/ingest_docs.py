"""CLI entry point to run Stage 1 PDF ingestion and chunking."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure backend/ is on sys.path when run directly
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.config import CHUNKS_OUTPUT_PATH, INGESTION_REPORT_PATH, RAW_PDF_DIR
from app.rag.ingestion import run_ingestion_pipeline


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Discovering PDFs in: {RAW_PDF_DIR}")
    report = run_ingestion_pipeline(
        raw_dir=RAW_PDF_DIR,
        chunks_output=CHUNKS_OUTPUT_PATH,
        report_output=INGESTION_REPORT_PATH,
    )

    print("\n=== STAGE 1 INGESTION SUMMARY ===")
    header = (
        f"{'Document Name':<46} {'Pages':>5} {'OK':>4} {'Flag':>4} "
        f"{'Chunks':>6} {'AvgTok':>7} {'Status':<8}"
    )
    print(header)
    print("-" * len(header))
    for doc in report.documents:
        print(
            f"{doc.document_name[:45]:<46} {doc.total_pages:>5} {doc.extracted_pages:>4} "
            f"{doc.failed_or_suspicious_pages:>4} {doc.num_chunks:>6} "
            f"{doc.avg_chunk_tokens:>7.1f} {doc.extraction_status:<8}"
        )

    print("-" * len(header))
    print(f"Total documents:                 {report.total_documents}")
    print(f"Total pages processed:           {report.total_pages}")
    print(f"Total extracted pages:           {report.total_extracted_pages}")
    print(f"Total failed/suspicious pages:   {report.total_failed_or_suspicious_pages}")
    print(f"Total chunks generated:          {report.total_chunks}")
    print(f"Total duplicate chunks removed:  {report.total_duplicates_removed}")
    print(f"Execution time:                  {report.execution_time_seconds:.2f}s")
    print(f"Chunks output:                   {report.chunks_file}")
    print(f"Report output:                   {INGESTION_REPORT_PATH}")


if __name__ == "__main__":
    main()
