"""Hybrid retrieval engine: FAISS CPU (IndexFlatIP) + BM25 (rank_bm25) + Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.rag.config import (
    BM25_CORPUS_PATH,
    CHUNK_MAPPING_PATH,
    CHUNKS_OUTPUT_PATH,
    DEFAULT_CANDIDATE_K,
    DEFAULT_TOP_K,
    EMBEDDING_DIM,
    EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    INDEX_METADATA_PATH,
    RRF_K,
)
from app.rag.embeddings import EmbeddingModel
from app.rag.schemas import DocumentChunk, IndexMetadata, RetrievalResponse, RetrievalResult

RetrievalMode = Literal["bm25", "dense", "hybrid"]

# Preserve legal references like 65(17), WI/01/DCC-P-25, bio-medical, rules, acronyms (no stemming)
LEGAL_TOKEN_RE = re.compile(
    r"[a-zA-Z0-9\u0900-\u097F]+(?:[/\-()][a-zA-Z0-9\u0900-\u097F]+)*\)?",
    re.UNICODE,
)


def tokenize_legal_text(text: str) -> List[str]:
    """
    Case-insensitive tokenizer preserving Indian regulatory terminology, rule/section
    numbers, hyphenated terms, document codes, and abbreviations without stemming.
    """
    if not text:
        return []
    tokens = [m.group(0).lower().strip("()") for m in LEGAL_TOKEN_RE.finditer(text)]
    return [t for t in tokens if t]


def compute_corpus_checksum(chunks: Sequence[DocumentChunk]) -> str:
    """Compute a deterministic SHA-256 checksum over chunk IDs and texts."""
    h = hashlib.sha256()
    for ch in chunks:
        h.update(ch.chunk_id.encode("utf-8"))
        h.update(b"|")
        h.update(ch.text.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_chunks_jsonl(chunks_path: Path = CHUNKS_OUTPUT_PATH) -> List[DocumentChunk]:
    """Load processed chunks from JSONL file."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    chunks: List[DocumentChunk] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(DocumentChunk.model_validate_json(line))
    return chunks


def reciprocal_rank_fusion(
    bm25_hits: Sequence[Tuple[str, int, float]],
    dense_hits: Sequence[Tuple[str, int, float]],
    k: int = RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> List[Dict[str, Optional[float]]]:
    """
    Combine ranked candidate lists using Reciprocal Rank Fusion:
        RRF(d) = SUM [1 / (k + rank(d))]   (1-based ranks)

    Input items are (chunk_id, one_based_rank, raw_score).
    Returns merged records sorted by descending RRF score (ties broken deterministically by chunk_id).
    Note: RRF scores are ranking scores, NOT calibrated probabilities.
    """
    merged: Dict[str, Dict] = {}

    for chunk_id, rank, score in bm25_hits:
        entry = merged.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "bm25_score": None,
                "bm25_rank": None,
                "dense_score": None,
                "dense_rank": None,
            },
        )
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["bm25_score"] = float(score)
        entry["bm25_rank"] = int(rank)

    for chunk_id, rank, score in dense_hits:
        entry = merged.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "bm25_score": None,
                "bm25_rank": None,
                "dense_score": None,
                "dense_rank": None,
            },
        )
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["dense_score"] = float(score)
        entry["dense_rank"] = int(rank)

    ordered = sorted(
        merged.values(),
        key=lambda x: (-x["rrf_score"], x["chunk_id"]),
    )
    return ordered[:top_k]


class HybridRetriever:
    """Persistent FAISS CPU + BM25 + RRF retriever."""

    def __init__(
        self,
        embedder: Optional[EmbeddingModel] = None,
        faiss_index_path: Path = FAISS_INDEX_PATH,
        bm25_corpus_path: Path = BM25_CORPUS_PATH,
        chunk_mapping_path: Path = CHUNK_MAPPING_PATH,
        metadata_path: Path = INDEX_METADATA_PATH,
        rrf_k: int = RRF_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        self.embedder = embedder or EmbeddingModel()
        self.faiss_index_path = Path(faiss_index_path)
        self.bm25_corpus_path = Path(bm25_corpus_path)
        self.chunk_mapping_path = Path(chunk_mapping_path)
        self.metadata_path = Path(metadata_path)
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

        self._faiss_index: Optional[faiss.IndexFlatIP] = None
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: List[List[str]] = []
        self._chunks: List[DocumentChunk] = []
        self._chunk_by_id: Dict[str, DocumentChunk] = {}
        self._metadata: Optional[IndexMetadata] = None

    @property
    def is_loaded(self) -> bool:
        return (
            self._faiss_index is not None
            and self._bm25 is not None
            and len(self._chunks) > 0
        )

    @property
    def metadata(self) -> Optional[IndexMetadata]:
        return self._metadata

    def index_exists(self) -> bool:
        return (
            self.faiss_index_path.exists()
            and self.bm25_corpus_path.exists()
            and self.chunk_mapping_path.exists()
            and self.metadata_path.exists()
        )

    def build_and_save(
        self,
        chunks: Sequence[DocumentChunk],
        show_progress_bar: bool = True,
    ) -> IndexMetadata:
        """Build FAISS IndexFlatIP + BM25Okapi indexes from chunks and persist them to disk."""
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        t_start = time.perf_counter()
        self.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)

        # Exclude blank chunks defensively
        eligible: List[DocumentChunk] = []
        excluded_reasons: Dict[str, int] = {}
        for ch in chunks:
            if not ch.text or not ch.text.strip():
                excluded_reasons["empty_text"] = excluded_reasons.get("empty_text", 0) + 1
                continue
            eligible.append(ch)

        if not eligible:
            raise ValueError("No eligible non-empty chunks to index.")

        # Verify token lengths & split any oversized chunks so nothing is silently truncated
        prepared_chunks, num_split = self.embedder.prepare_chunks_no_truncation(eligible)
        if num_split > 0:
            excluded_reasons["oversized_split_into_parts"] = num_split

        # Dense embeddings
        t_emb = time.perf_counter()
        passages = [ch.text for ch in prepared_chunks]
        embeddings = self.embedder.embed_passages(passages, show_progress_bar=show_progress_bar)
        emb_time = round(time.perf_counter() - t_emb, 2)

        if embeddings.ndim != 2 or embeddings.shape[0] != len(prepared_chunks):
            raise ValueError(f"Unexpected embedding matrix shape: {embeddings.shape}")

        # Ensure L2 normalization for exact cosine similarity via IndexFlatIP
        faiss.normalize_L2(embeddings)
        dim = int(embeddings.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        # BM25 tokenized corpus (JSON)
        tokenized_corpus = [tokenize_legal_text(ch.text) for ch in prepared_chunks]
        bm25 = BM25Okapi(tokenized_corpus)

        # Persist artifacts
        faiss.write_index(index, str(self.faiss_index_path))

        with self.bm25_corpus_path.open("w", encoding="utf-8") as f:
            json.dump(tokenized_corpus, f, ensure_ascii=False)

        with self.chunk_mapping_path.open("w", encoding="utf-8") as f:
            json.dump(
                [ch.model_dump() for ch in prepared_chunks],
                f,
                indent=2,
                ensure_ascii=False,
            )

        checksum = compute_corpus_checksum(prepared_chunks)
        total_time = round(time.perf_counter() - t_start, 2)

        metadata = IndexMetadata(
            model_name=self.embedder.model_name,
            model_revision=self.embedder.model_revision,
            embedding_dimension=dim,
            max_seq_length=self.embedder.max_seq_length,
            query_instruction=self.embedder.query_instruction,
            num_indexed_chunks=len(prepared_chunks),
            num_excluded_chunks=sum(v for k, v in excluded_reasons.items() if k != "oversized_split_into_parts"),
            excluded_reasons=excluded_reasons,
            created_at=datetime.now(timezone.utc).isoformat(),
            corpus_checksum=checksum,
            embedding_time_seconds=emb_time,
            indexing_time_seconds=total_time,
            faiss_index_size_bytes=self.faiss_index_path.stat().st_size,
            bm25_corpus_size_bytes=self.bm25_corpus_path.stat().st_size,
            preprocessing_config={
                "tokenizer": "legal_regex_no_stemming",
                "lowercase": True,
                "preserves_rule_numbers": True,
                "preserves_abbreviations": True,
                "rrf_k": self.rrf_k,
                "default_candidate_k": self.candidate_k,
            },
        )

        with self.metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata.model_dump(), f, indent=2, ensure_ascii=False)

        # Keep loaded in memory
        self._faiss_index = index
        self._bm25 = bm25
        self._tokenized_corpus = tokenized_corpus
        self._chunks = list(prepared_chunks)
        self._chunk_by_id = {ch.chunk_id: ch for ch in prepared_chunks}
        self._metadata = metadata
        return metadata

    def load(self, validate_chunks_path: Optional[Path] = None) -> None:
        """Load persisted indexes from disk and validate compatibility/staleness."""
        missing = [
            str(p)
            for p in (
                self.faiss_index_path,
                self.bm25_corpus_path,
                self.chunk_mapping_path,
                self.metadata_path,
            )
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing RAG index file(s): " + ", ".join(missing) + ". Run scripts/build_index.py first."
            )

        with self.metadata_path.open("r", encoding="utf-8") as f:
            metadata = IndexMetadata.model_validate(json.load(f))

        index = faiss.read_index(str(self.faiss_index_path))
        if index.d != metadata.embedding_dimension:
            raise ValueError(
                f"FAISS index dimension mismatch: index has {index.d}, metadata expects {metadata.embedding_dimension}."
            )
        if metadata.model_name != self.embedder.model_name:
            raise ValueError(
                f"Embedding model mismatch: index built with {metadata.model_name}, "
                f"retriever configured with {self.embedder.model_name}."
            )

        with self.chunk_mapping_path.open("r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        chunks = [DocumentChunk.model_validate(row) for row in raw_chunks]

        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index count mismatch: FAISS has {index.ntotal} vectors, mapping has {len(chunks)} chunks."
            )

        with self.bm25_corpus_path.open("r", encoding="utf-8") as f:
            tokenized_corpus = json.load(f)

        if len(tokenized_corpus) != len(chunks):
            raise ValueError(
                f"BM25 corpus mismatch: {len(tokenized_corpus)} entries vs {len(chunks)} chunks."
            )

        if validate_chunks_path is not None and validate_chunks_path.exists():
            source_chunks = load_chunks_jsonl(validate_chunks_path)
            if compute_corpus_checksum(source_chunks) != metadata.corpus_checksum:
                raise ValueError(
                    "Index is stale: source chunks.jsonl checksum differs from persisted index metadata. "
                    "Rebuild using scripts/build_index.py."
                )

        self._faiss_index = index
        self._chunks = chunks
        self._chunk_by_id = {ch.chunk_id: ch for ch in chunks}
        self._tokenized_corpus = tokenized_corpus
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._metadata = metadata

    def _search_bm25(self, query: str, top_k: int) -> List[Tuple[str, int, float]]:
        q_tokens = tokenize_legal_text(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        hits: List[Tuple[str, int, float]] = []
        for rank_idx, doc_idx in enumerate(ranked_indices, start=1):
            sc = float(scores[doc_idx])
            hits.append((self._chunks[int(doc_idx)].chunk_id, rank_idx, sc))
        return hits

    def _search_dense(self, query: str, top_k: int) -> List[Tuple[str, int, float]]:
        q_vec = self.embedder.embed_query(query)
        faiss.normalize_L2(q_vec)
        k = min(top_k, self._faiss_index.ntotal)
        scores, indices = self._faiss_index.search(q_vec, k)
        hits: List[Tuple[str, int, float]] = []
        for rank_idx, (doc_idx, sc) in enumerate(zip(indices[0], scores[0]), start=1):
            if int(doc_idx) < 0:
                continue
            hits.append((self._chunks[int(doc_idx)].chunk_id, rank_idx, float(sc)))
        return hits

    def _make_result(
        self,
        rank: int,
        chunk_id: str,
        mode: str,
        bm25_score: Optional[float] = None,
        dense_score: Optional[float] = None,
        rrf_score: Optional[float] = None,
        bm25_rank: Optional[int] = None,
        dense_rank: Optional[int] = None,
    ) -> RetrievalResult:
        ch = self._chunk_by_id[chunk_id]
        return RetrievalResult(
            rank=rank,
            chunk_id=ch.chunk_id,
            document_name=ch.document_name,
            document_type=ch.document_type,
            section=ch.section,
            page_start=ch.page_start,
            page_end=ch.page_end,
            year=ch.year,
            text=ch.text,
            token_count=ch.token_count,
            retrieval_mode=mode,
            bm25_score=round(bm25_score, 4) if bm25_score is not None else None,
            dense_score=round(dense_score, 4) if dense_score is not None else None,
            rrf_score=round(rrf_score, 6) if rrf_score is not None else None,
            bm25_rank=bm25_rank,
            dense_rank=dense_rank,
        )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = DEFAULT_TOP_K,
    ) -> RetrievalResponse:
        """Retrieve relevant regulatory chunks using bm25, dense, or hybrid (RRF) mode."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Use 'bm25', 'dense', or 'hybrid'.")
        if not self.is_loaded:
            self.load()

        t0 = time.perf_counter()
        results: List[RetrievalResult] = []
        seen_ids: set[str] = set()

        if mode == "bm25":
            hits = self._search_bm25(query, top_k=top_k)
            for chunk_id, rank, score in hits:
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                results.append(
                    self._make_result(
                        rank=len(results) + 1,
                        chunk_id=chunk_id,
                        mode="bm25",
                        bm25_score=score,
                        bm25_rank=rank,
                    )
                )
        elif mode == "dense":
            hits = self._search_dense(query, top_k=top_k)
            for chunk_id, rank, score in hits:
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                results.append(
                    self._make_result(
                        rank=len(results) + 1,
                        chunk_id=chunk_id,
                        mode="dense",
                        dense_score=score,
                        dense_rank=rank,
                    )
                )
        else:
            cand_k = max(self.candidate_k, top_k)
            bm25_hits = self._search_bm25(query, top_k=cand_k)
            dense_hits = self._search_dense(query, top_k=cand_k)
            fused = reciprocal_rank_fusion(
                bm25_hits=bm25_hits,
                dense_hits=dense_hits,
                k=self.rrf_k,
                top_k=top_k,
            )
            for item in fused:
                cid = item["chunk_id"]
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                results.append(
                    self._make_result(
                        rank=len(results) + 1,
                        chunk_id=cid,
                        mode="hybrid",
                        bm25_score=item["bm25_score"],
                        dense_score=item["dense_score"],
                        rrf_score=item["rrf_score"],
                        bm25_rank=item["bm25_rank"],
                        dense_rank=item["dense_rank"],
                    )
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrievalResponse(
            query=query.strip(),
            mode=mode,
            top_k=top_k,
            latency_ms=latency_ms,
            results=results,
        )
