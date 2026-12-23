"""CLI script to build persistent FAISS CPU + BM25 indexes from processed chunks."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.config import (
    BM25_CORPUS_PATH,
    CHUNK_MAPPING_PATH,
    CHUNKS_OUTPUT_PATH,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
)
from app.rag.retriever import HybridRetriever, load_chunks_jsonl


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"Loading chunks from: {CHUNKS_OUTPUT_PATH}")
    chunks = load_chunks_jsonl(CHUNKS_OUTPUT_PATH)
    print(f"Loaded {len(chunks)} chunks.")

    retriever = HybridRetriever(
        faiss_index_path=FAISS_INDEX_PATH,
        bm25_corpus_path=BM25_CORPUS_PATH,
        chunk_mapping_path=CHUNK_MAPPING_PATH,
        metadata_path=INDEX_METADATA_PATH,
    )
    meta = retriever.build_and_save(chunks, show_progress_bar=True)

    print("\n=== STAGE 2 INDEX BUILD COMPLETE ===")
    print(f"Model name:              {meta.model_name}")
    print(f"Model revision:          {meta.model_revision}")
    print(f"Embedding dimension:     {meta.embedding_dimension}")
    print(f"Max seq length:          {meta.max_seq_length}")
    print(f"Indexed chunks:          {meta.num_indexed_chunks}")
    print(f"Excluded chunks:         {meta.num_excluded_chunks} ({meta.excluded_reasons})")
    print(f"Corpus checksum:         {meta.corpus_checksum[:16]}...")
    print(f"Embedding time:          {meta.embedding_time_seconds:.2f}s")
    print(f"Total indexing time:     {meta.indexing_time_seconds:.2f}s")
    print(f"FAISS index size:        {meta.faiss_index_size_bytes:,} bytes ({FAISS_INDEX_PATH})")
    print(f"BM25 corpus size:        {meta.bm25_corpus_size_bytes:,} bytes ({BM25_CORPUS_PATH})")
    print(f"Chunk mapping:           {CHUNK_MAPPING_PATH}")
    print(f"Index metadata:          {INDEX_METADATA_PATH}")


if __name__ == "__main__":
    main()
