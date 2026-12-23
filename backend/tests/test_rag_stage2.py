"""Unit tests for Stage 2 hybrid retrieval (embeddings, FAISS, BM25, RRF)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.retriever import (
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize_legal_text,
)
from app.rag.schemas import DocumentChunk


class DeterministicMockEmbedder:
    """Fast deterministic normalized embedder for unit tests (no network/GPU)."""

    model_name = "mock-bge-small"
    model_revision = "unit-test"
    max_seq_length = 64
    query_instruction = "query: "
    dimension = 384

    def _encode_one(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(int(hashlib.md5(text.lower().encode("utf-8")).hexdigest()[:8], 16))
        vec = rng.normal(size=self.dimension).astype(np.float32)
        # Inject keyword signal so semantic test queries rank relevant mocks higher
        t = text.lower()
        if "expired" in t or "medicine" in t:
            vec[0] += 8.0
        if "schedule iii" in t or "authority" in t or "authorities" in t:
            vec[1] += 8.0
        if "segregat" in t or "yellow" in t:
            vec[2] += 8.0
        norm = np.linalg.norm(vec)
        return vec / max(norm, 1e-12)

    def prepare_chunks_no_truncation(self, chunks: Sequence[DocumentChunk]) -> Tuple[List[DocumentChunk], int]:
        prepared: List[DocumentChunk] = []
        splits = 0
        for ch in chunks:
            words = ch.text.split()
            if len(words) > 50:
                splits += 1
                prepared.append(ch.model_copy(update={"chunk_id": f"{ch.chunk_id}_p1", "text": " ".join(words[:40])}))
                prepared.append(ch.model_copy(update={"chunk_id": f"{ch.chunk_id}_p2", "text": " ".join(words[30:])}))
            else:
                prepared.append(ch)
        return prepared, splits

    def embed_passages(self, texts: Sequence[str], show_progress_bar: bool = False) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        return self._encode_one(query).reshape(1, -1).astype(np.float32)


def _sample_chunks() -> List[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c1",
            document_name="BMW_Rules.pdf",
            document_type="rule",
            section="Schedule I",
            page_start=15,
            page_end=15,
            year=2016,
            text="Expired or discarded medicines shall be segregated in yellow non-chlorinated plastic bags.",
            token_count=12,
        ),
        DocumentChunk(
            chunk_id="c2",
            document_name="BMW_Rules.pdf",
            document_type="rule",
            section="Schedule III",
            page_start=21,
            page_end=21,
            year=2016,
            text="Schedule III lists prescribed authorities and corresponding duties under Rule 6 and 9(3).",
            token_count=14,
        ),
        DocumentChunk(
            chunk_id="c3",
            document_name="Guidance.pdf",
            document_type="guidance",
            section="Section 5",
            page_start=4,
            page_end=5,
            year=2025,
            text="Unused drugs collected under WI/01/DCC-P-25 require secure disposal via CBWTF incineration.",
            token_count=13,
        ),
    ]


def test_embedding_dim_and_normalization() -> None:
    emb = DeterministicMockEmbedder()
    mat = emb.embed_passages([c.text for c in _sample_chunks()])
    assert mat.shape == (3, 384)
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_legal_tokenizer_preserves_terms() -> None:
    toks = tokenize_legal_text("Rule 65(17) under WI/01/DCC-P-25 for bio-medical waste & CBWTF.")
    assert "65(17" in toks or "65(17)" in toks or any("65" in t for t in toks)
    assert any("wi/01/dcc-p-25" == t for t in toks)
    assert "bio-medical" in toks
    assert "cbwtf" in toks


def test_rrf_ranking_correctness() -> None:
    bm25_hits = [("c1", 1, 5.2), ("c2", 2, 3.1)]
    dense_hits = [("c2", 1, 0.91), ("c3", 2, 0.72), ("c1", 3, 0.65)]
    fused = reciprocal_rank_fusion(bm25_hits, dense_hits, k=60, top_k=3)

    expected_c2 = 1.0 / (60 + 2) + 1.0 / (60 + 1)
    expected_c1 = 1.0 / (60 + 1) + 1.0 / (60 + 3)
    expected_c3 = 1.0 / (60 + 2)

    by_id = {x["chunk_id"]: x for x in fused}
    assert np.isclose(by_id["c2"]["rrf_score"], expected_c2)
    assert np.isclose(by_id["c1"]["rrf_score"], expected_c1)
    assert np.isclose(by_id["c3"]["rrf_score"], expected_c3)
    assert fused[0]["chunk_id"] == "c2"  # higher RRF than c1
    assert fused[-1]["chunk_id"] == "c3"


def test_faiss_persistence_reload_and_modes(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        embedder=DeterministicMockEmbedder(),
        faiss_index_path=tmp_path / "faiss.index",
        bm25_corpus_path=tmp_path / "bm25_corpus.json",
        chunk_mapping_path=tmp_path / "chunk_mapping.json",
        metadata_path=tmp_path / "index_metadata.json",
    )
    meta = retriever.build_and_save(_sample_chunks())
    assert meta.embedding_dimension == 384
    assert meta.num_indexed_chunks == 3
    assert (tmp_path / "faiss.index").exists()
    assert (tmp_path / "bm25_corpus.json").exists()
    assert (tmp_path / "chunk_mapping.json").exists()
    assert (tmp_path / "index_metadata.json").exists()

    # Reload into fresh retriever instance
    reloaded = HybridRetriever(
        embedder=DeterministicMockEmbedder(),
        faiss_index_path=tmp_path / "faiss.index",
        bm25_corpus_path=tmp_path / "bm25_corpus.json",
        chunk_mapping_path=tmp_path / "chunk_mapping.json",
        metadata_path=tmp_path / "index_metadata.json",
    )
    reloaded.load()

    for mode in ("bm25", "dense", "hybrid"):
        resp = reloaded.retrieve("expired medicines", mode=mode, top_k=3)
        assert len(resp.results) == 3
        ids = [r.chunk_id for r in resp.results]
        assert len(ids) == len(set(ids))  # no duplicate results
        # Metadata preserved
        assert resp.results[0].document_name in {"BMW_Rules.pdf", "Guidance.pdf"}
        assert resp.results[0].page_start >= 1

    bm25_resp = reloaded.retrieve("Schedule III", mode="bm25", top_k=3)
    assert bm25_resp.results[0].chunk_id == "c2"
    assert bm25_resp.results[0].bm25_score is not None

    dense_resp = reloaded.retrieve("expired medicines", mode="dense", top_k=3)
    assert dense_resp.results[0].chunk_id == "c1"
    assert dense_resp.results[0].dense_score is not None


def test_empty_query_and_missing_index_handling(tmp_path: Path) -> None:
    missing = HybridRetriever(
        embedder=DeterministicMockEmbedder(),
        faiss_index_path=tmp_path / "missing.index",
        bm25_corpus_path=tmp_path / "missing_bm25.json",
        chunk_mapping_path=tmp_path / "missing_map.json",
        metadata_path=tmp_path / "missing_meta.json",
    )
    with pytest.raises(FileNotFoundError):
        missing.load()

    missing.build_and_save(_sample_chunks())
    with pytest.raises(ValueError):
        missing.retrieve("   ", mode="hybrid")


def test_oversized_chunk_split_no_truncation(tmp_path: Path) -> None:
    oversized = DocumentChunk(
        chunk_id="big1",
        document_name="BMW_Rules.pdf",
        document_type="rule",
        section="Rule 10",
        page_start=5,
        page_end=6,
        year=2016,
        text=" ".join(["pharmaceutical"] * 80),
        token_count=80,
    )
    retriever = HybridRetriever(
        embedder=DeterministicMockEmbedder(),
        faiss_index_path=tmp_path / "faiss.index",
        bm25_corpus_path=tmp_path / "bm25_corpus.json",
        chunk_mapping_path=tmp_path / "chunk_mapping.json",
        metadata_path=tmp_path / "index_metadata.json",
    )
    meta = retriever.build_and_save([oversized])
    assert meta.num_indexed_chunks == 2
    assert meta.excluded_reasons.get("oversized_split_into_parts") == 1
