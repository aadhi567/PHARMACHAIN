"""Cross-Encoder reranking module using Sentence Transformers (CPU)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from app.rag.config import RERANKER_MAX_LENGTH, RERANKER_MODEL_NAME
from app.rag.schemas import RetrievalResult

logger = logging.getLogger(__name__)


def _resolve_hf_revision(model_name: str) -> Optional[str]:
    """Read cached Hugging Face commit hash for reproducibility."""
    try:
        cache_slug = "models--" + model_name.replace("/", "--")
        hub_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_slug
        ref_main = hub_root / "refs" / "main"
        if ref_main.exists():
            return ref_main.read_text(encoding="utf-8").strip() or None
        snapshots = hub_root / "snapshots"
        if snapshots.exists():
            snaps = sorted(p.name for p in snapshots.iterdir() if p.is_dir())
            return snaps[0] if snaps else None
    except Exception:
        pass
    return None


class CrossEncoderReranker:
    """Lazy-loaded CPU CrossEncoder for reranking top hybrid retrieval candidates."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        device: str = "cpu",
        max_length: int = RERANKER_MAX_LENGTH,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self._model = None
        self._model_revision: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_revision(self) -> Optional[str]:
        return self._model_revision

    def load(self) -> None:
        """Load the pretrained CrossEncoder lazily on CPU and cache it."""
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder %s on %s...", self.model_name, self.device)
        t0 = time.perf_counter()
        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
            max_length=self.max_length,
        )
        self._model_revision = _resolve_hf_revision(self.model_name)
        logger.info(
            "Loaded %s in %.2fs (revision=%s)",
            self.model_name,
            time.perf_counter() - t0,
            self._model_revision,
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> Tuple[List[RetrievalResult], float]:
        """
        Score each (query, candidate.text) pair and return (top_k_reranked, latency_ms).

        Note: Raw cross-encoder logits are NOT calibrated probabilities.
        Original retrieval scores, ranks, and citation metadata are preserved.
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if not candidates:
            return [], 0.0

        self.load()
        t0 = time.perf_counter()

        pairs = [(query.strip(), cand.text) for cand in candidates]
        raw_scores = self._model.predict(pairs, show_progress_bar=False)
        scores = [float(s) for s in raw_scores]

        scored = [
            (cand, score, cand.rank)
            for cand, score in zip(candidates, scores)
        ]
        # Sort by descending raw logit; break ties deterministically by original rank then chunk_id
        scored.sort(key=lambda x: (-x[1], x[2], x[0].chunk_id))

        reranked: List[RetrievalResult] = []
        for new_rank, (cand, logit, pre_rank) in enumerate(scored[:top_k], start=1):
            reranked.append(
                cand.model_copy(
                    update={
                        "rank": new_rank,
                        "retrieval_mode": "hybrid_reranked",
                        "rerank_score": round(logit, 4),
                        "pre_rerank_rank": pre_rank,
                    }
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return reranked, latency_ms
