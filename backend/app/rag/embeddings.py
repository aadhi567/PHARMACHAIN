"""CPU-based dense embedding wrapper using Sentence Transformers (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from app.rag.config import (
    BGE_QUERY_INSTRUCTION,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DIM,
    EMBEDDING_MAX_SEQ_LENGTH,
    EMBEDDING_MODEL_NAME,
)
from app.rag.schemas import DocumentChunk

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Lazy-loaded SentenceTransformers embedding model running on CPU."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str = "cpu",
        max_seq_length: int = EMBEDDING_MAX_SEQ_LENGTH,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        batch_size: int = EMBEDDING_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_seq_length = max_seq_length
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self._model = None
        self._model_revision: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the pretrained model lazily on CPU and cache it in memory."""
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s on %s...", self.model_name, self.device)
        t0 = time.perf_counter()
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self._model.max_seq_length = self.max_seq_length
        # Attempt to record exact HF commit hash / revision from config or local cache
        try:
            first_module = self._model._first_module()
            cfg = getattr(first_module.auto_model, "config", None)
            rev = getattr(cfg, "_commit_hash", None)
            if not rev:
                from pathlib import Path
                cache_slug = "models--" + self.model_name.replace("/", "--")
                hub_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_slug
                ref_main = hub_root / "refs" / "main"
                if ref_main.exists():
                    rev = ref_main.read_text(encoding="utf-8").strip() or None
                elif (hub_root / "snapshots").exists():
                    snaps = sorted(p.name for p in (hub_root / "snapshots").iterdir() if p.is_dir())
                    rev = snaps[0] if snaps else None
            self._model_revision = rev
        except Exception:
            self._model_revision = None
        logger.info("Loaded %s in %.2fs (revision=%s)", self.model_name, time.perf_counter() - t0, self._model_revision)

    @property
    def model_revision(self) -> Optional[str]:
        return self._model_revision

    @property
    def dimension(self) -> int:
        if self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return EMBEDDING_DIM

    def count_tokens(self, text: str) -> int:
        """Count exact tokens using the underlying model tokenizer."""
        self.load()
        tokenizer = self._model.tokenizer
        encoded = tokenizer(text, add_special_tokens=True, truncation=False)
        return len(encoded["input_ids"])

    def split_oversized_chunk(
        self,
        chunk: DocumentChunk,
        safe_max_tokens: Optional[int] = None,
        overlap_tokens: int = 48,
    ) -> List[DocumentChunk]:
        """
        Check exact tokenizer length and split oversized chunks with token overlap
        to prevent silent truncation during embedding generation.
        """
        self.load()
        limit = safe_max_tokens or (self.max_seq_length - 2)  # reserve [CLS]/[SEP]
        tokenizer = self._model.tokenizer
        ids = tokenizer.encode(chunk.text, add_special_tokens=False)
        if len(ids) <= limit:
            return [chunk]

        parts: List[DocumentChunk] = []
        start = 0
        part_num = 1
        while start < len(ids):
            end = min(start + limit, len(ids))
            sub_ids = ids[start:end]
            sub_text = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
            if sub_text:
                parts.append(
                    chunk.model_copy(
                        update={
                            "chunk_id": f"{chunk.chunk_id}_p{part_num}",
                            "text": sub_text,
                            "token_count": len(sub_ids),
                        }
                    )
                )
                part_num += 1
            if end >= len(ids):
                break
            next_start = end - overlap_tokens
            start = next_start if next_start > start else end
        return parts

    def prepare_chunks_no_truncation(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> Tuple[List[DocumentChunk], int]:
        """
        Verify every chunk against the model tokenizer limit and split oversized ones.
        Returns (prepared_chunks, num_oversized_split).
        """
        self.load()
        prepared: List[DocumentChunk] = []
        num_split = 0
        for ch in chunks:
            sub_chunks = self.split_oversized_chunk(ch)
            if len(sub_chunks) > 1:
                num_split += 1
            prepared.extend(sub_chunks)
        return prepared, num_split

    def embed_passages(
        self,
        texts: Sequence[str],
        batch_size: Optional[int] = None,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """Generate L2-normalized float32 embeddings for document passages (no query prefix)."""
        self.load()
        bs = batch_size or self.batch_size
        vectors = self._model.encode(
            list(texts),
            batch_size=bs,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate an L2-normalized float32 embedding for a search query using BGE instruction."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        self.load()
        formatted = f"{self.query_instruction}{query.strip()}"
        vec = self._model.encode(
            [formatted],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32)
