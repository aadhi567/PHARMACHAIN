"""End-to-end grounded RAG pipeline with strict claim-level citation & completeness validation."""

from __future__ import annotations

import re
import time
from typing import List, Optional, Sequence, Tuple

from app.rag.config import (
    ABSTENTION_TEXT,
    DEFAULT_CANDIDATE_K,
    DEFAULT_TOP_K,
    MAX_CONTEXT_TOKENS,
    MAX_EVIDENCE_FOR_GENERATION,
    PROVISIONAL_MIN_DENSE_SCORE,
    PROVISIONAL_MIN_RERANK_LOGIT,
    REGULATORY_DISCLAIMER,
)
from app.rag.generator import GroundedLLMGenerator
from app.rag.ingestion import approx_token_count
from app.rag.reranker import CrossEncoderReranker
from app.rag.retriever import HybridRetriever
from app.rag.schemas import (
    CitationItem,
    LatencyBreakdown,
    RAGResponse,
    RetrievalResult,
)

CITATION_TAG_RE = re.compile(r"\[(\d+)\]")
COMPLETE_ENDINGS = (".", "!", "?", '."', '!"', '?"', ".'", "]", ")")


def build_citations_and_context(
    passages: Sequence[RetrievalResult],
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> Tuple[str, List[CitationItem], List[RetrievalResult]]:
    """
    Build a token-budgeted context string and programmatic citation table
    strictly from retrieved passages.
    """
    context_blocks: List[str] = []
    citations: List[CitationItem] = []
    selected_passages: List[RetrievalResult] = []
    used_tokens = 0

    for idx, p in enumerate(passages, start=1):
        page_range = (
            str(p.page_start)
            if p.page_start == p.page_end
            else f"{p.page_start}-{p.page_end}"
        )
        doc_type = p.document_type or "unknown"
        year_str = str(p.year) if p.year is not None else "unknown year"
        sec_str = p.section or "Unspecified section"

        header = (
            f"[{idx}] Document: {p.document_name} | Type: {doc_type} | "
            f"Year: {year_str} | Section: {sec_str} | Page(s): {page_range}"
        )
        block = f"{header}\n{p.text.strip()}"
        block_tokens = approx_token_count(block)

        if context_blocks and used_tokens + block_tokens > max_context_tokens:
            break

        if not context_blocks and block_tokens > max_context_tokens:
            words = p.text.split()
            allowed_words = max(40, int(len(words) * (max_context_tokens / max(block_tokens, 1))))
            trimmed_text = " ".join(words[:allowed_words]).strip()
            block = f"{header}\n{trimmed_text}"
            block_tokens = approx_token_count(block)

        context_blocks.append(block)
        used_tokens += block_tokens
        selected_passages.append(p)

        excerpt = " ".join(p.text.split())[:320]
        citations.append(
            CitationItem(
                citation_id=idx,
                document_name=p.document_name,
                document_type=p.document_type,
                section=p.section,
                page_range=page_range,
                year=p.year,
                supporting_excerpt=excerpt,
                chunk_id=p.chunk_id,
            )
        )

    return "\n\n---\n\n".join(context_blocks), citations, selected_passages


def validate_and_filter_citations(
    answer: str,
    valid_citation_ids: set[int],
) -> Tuple[str, List[int], List[int]]:
    """
    Validate bracketed citation tags [N] in generated answer.
    Strips invalid citation IDs that do not correspond to supplied passages.
    Returns (cleaned_answer, valid_used_ids, invalid_stripped_ids).
    """
    if not answer:
        return answer, [], []

    found_ids = [int(m) for m in CITATION_TAG_RE.findall(answer)]
    invalid_ids = sorted({cid for cid in found_ids if cid not in valid_citation_ids})
    valid_used_ids = sorted({cid for cid in found_ids if cid in valid_citation_ids})

    if not invalid_ids:
        return answer, valid_used_ids, []

    def _replace(match: re.Match[str]) -> str:
        cid = int(match.group(1))
        return match.group(0) if cid in valid_citation_ids else ""

    cleaned = CITATION_TAG_RE.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()
    return cleaned, valid_used_ids, invalid_ids


def is_answer_complete(answer: str) -> bool:
    """Check whether the generated text ends cleanly rather than truncating mid-sentence."""
    stripped = (answer or "").strip()
    if len(stripped) < 12:
        return False
    # Strip trailing citation markers like " [1]" so punctuation check inspects actual prose
    prose_end = re.sub(r"(?:\s*\[\d+\])+\s*$", "", stripped).strip()
    if not prose_end:
        return False
    return prose_end.endswith(COMPLETE_ENDINGS) or stripped.endswith((".]", "!]", "?]"))


def is_evidence_sufficient(
    passages: Sequence[RetrievalResult],
    use_reranker: bool,
    min_dense_score: float = PROVISIONAL_MIN_DENSE_SCORE,
    min_rerank_logit: float = PROVISIONAL_MIN_RERANK_LOGIT,
) -> bool:
    """
    Provisional evidence threshold gate (must be calibrated on labelled tuning data).
    Returns False when no passages exist or top evidence falls below threshold.
    """
    if not passages:
        return False
    top = passages[0]
    if use_reranker and top.rerank_score is not None:
        return top.rerank_score >= min_rerank_logit
    dense_scores = [p.dense_score for p in passages if p.dense_score is not None]
    if dense_scores:
        return max(dense_scores) >= min_dense_score
    return True


class RegulatoryRAGPipeline:
    """Complete PharmaGuard Regulatory Intelligence RAG pipeline."""

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        generator: Optional[GroundedLLMGenerator] = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        top_k: int = DEFAULT_TOP_K,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        max_evidence_for_generation: int = MAX_EVIDENCE_FOR_GENERATION,
        min_dense_score: float = PROVISIONAL_MIN_DENSE_SCORE,
        min_rerank_logit: float = PROVISIONAL_MIN_RERANK_LOGIT,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.reranker = reranker or CrossEncoderReranker()
        self.generator = generator or GroundedLLMGenerator()
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.max_evidence_for_generation = max_evidence_for_generation
        self.min_dense_score = min_dense_score
        self.min_rerank_logit = min_rerank_logit

    def ask(
        self,
        question: str,
        use_reranker: bool = True,
        generate_answer: bool = True,
        top_k: Optional[int] = None,
        require_inline_citations: bool = True,
    ) -> RAGResponse:
        """Execute end-to-end RAG query with strict grounding and citation validation."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            raise ValueError("Question must not be empty.")

        t_total = time.perf_counter()
        k = top_k or self.top_k
        retrieval_mode = "hybrid_reranked" if use_reranker else "hybrid"

        if not self.retriever.is_loaded:
            self.retriever.load()

        # 1. Hybrid retrieval (BM25 + FAISS + RRF)
        retrieve_k = max(self.candidate_k, k) if use_reranker else k
        ret_resp = self.retriever.retrieve(cleaned_q, mode="hybrid", top_k=retrieve_k)
        retrieval_ms = ret_resp.latency_ms
        candidates = ret_resp.results

        # 2. Optional Cross-Encoder reranking
        rerank_ms = 0.0
        if use_reranker and candidates:
            passages, rerank_ms = self.reranker.rerank(cleaned_q, candidates, top_k=k)
        else:
            passages = candidates[:k]

        # Build full retrieved citation metadata (for UI display of passages)
        _, all_citations, _ = build_citations_and_context(
            passages,
            max_context_tokens=99999,
        )

        # Build lean token-budgeted context strictly for generation
        gen_passages = passages[: min(k, self.max_evidence_for_generation)]
        context_block, gen_citations, _ = build_citations_and_context(
            gen_passages,
            max_context_tokens=self.max_context_tokens,
        )

        sufficient = is_evidence_sufficient(
            passages,
            use_reranker=use_reranker,
            min_dense_score=self.min_dense_score,
            min_rerank_logit=self.min_rerank_logit,
        )

        gen_ms = 0.0
        abstained = False
        warning: Optional[str] = None
        generation_status = "not_requested"
        invalid_stripped: List[int] = []
        used_citations: List[CitationItem] = []

        if not generate_answer:
            answer = ""
            generation_status = "not_requested"
            used_citations = all_citations
        elif not sufficient:
            answer = ABSTENTION_TEXT
            abstained = True
            generation_status = "abstained"
            warning = "Insufficient regulatory evidence met the provisional retrieval threshold. Displaying closest passages for manual review."
            used_citations = []
        else:
            raw_answer, gen_ms = self.generator.generate(cleaned_q, context_block)
            if ABSTENTION_TEXT.lower() in raw_answer.lower() and len(raw_answer) <= len(ABSTENTION_TEXT) + 25:
                answer = ABSTENTION_TEXT
                abstained = True
                generation_status = "abstained"
                used_citations = []
            else:
                valid_ids = {c.citation_id for c in gen_citations}
                cleaned_answer, valid_used_ids, invalid_stripped = validate_and_filter_citations(
                    raw_answer,
                    valid_ids,
                )
                complete = is_answer_complete(cleaned_answer)

                if require_inline_citations and not valid_used_ids:
                    # Suppress unverified prose rather than presenting unsupported regulatory advice
                    answer = ""
                    generation_status = "suppressed_unverified"
                    warning = (
                        "Generated answer was suppressed because it did not include valid inline citations "
                        "to the retrieved passages. Review the original source excerpts below."
                    )
                    used_citations = []
                elif not complete:
                    answer = ""
                    generation_status = "suppressed_unverified"
                    warning = (
                        "Generated answer was suppressed because it appeared incomplete or truncated. "
                        "Review the original source excerpts below."
                    )
                    used_citations = []
                else:
                    answer = cleaned_answer
                    generation_status = "verified"
                    # Attach ONLY citations actually referenced inline in the answer
                    used_citations = [c for c in gen_citations if c.citation_id in set(valid_used_ids)]
                    if invalid_stripped:
                        warning = f"Removed unverified citation tag(s): {invalid_stripped}."

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        return RAGResponse(
            question=cleaned_q,
            answer=answer,
            abstained=abstained,
            generation_status=generation_status,
            warning=warning,
            disclaimer=REGULATORY_DISCLAIMER,
            citations=used_citations,
            retrieved_passages=passages,
            retrieval_mode=retrieval_mode,
            embedding_model=self.retriever.embedder.model_name,
            reranker_model=self.reranker.model_name if use_reranker else None,
            generation_model=self.generator.model_name if generate_answer else None,
            invalid_citations_stripped=invalid_stripped,
            latency_ms=LatencyBreakdown(
                retrieval=round(retrieval_ms, 2),
                reranking=round(rerank_ms, 2),
                generation=round(gen_ms, 2),
                total=total_ms,
            ),
        )
