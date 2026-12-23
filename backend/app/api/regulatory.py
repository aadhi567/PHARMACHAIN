"""FastAPI router for PharmaGuard Regulatory Intelligence RAG endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import List, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.config import (
    CHUNK_MAPPING_PATH,
    EMBEDDING_MODEL_NAME,
    GENERATION_MODEL_NAME,
    GENERATION_TIMEOUT_SECONDS,
    INDEX_METADATA_PATH,
    INGESTION_REPORT_PATH,
    REGULATORY_DISCLAIMER,
    RERANKER_MODEL_NAME,
)
from app.rag.pipeline import RegulatoryRAGPipeline
from app.rag.schemas import RAGResponse, RagDocumentInfo, RagStatusResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/regulatory", tags=["Regulatory AI Assistant"])

# Singleton lazy pipeline instance (models never load at app startup)
_pipeline: Optional[RegulatoryRAGPipeline] = None
_generation_semaphore = asyncio.Semaphore(1)


def get_rag_pipeline() -> RegulatoryRAGPipeline:
    """Return lazily initialized singleton RegulatoryRAGPipeline."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RegulatoryRAGPipeline()
    return _pipeline


class RegulatoryAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, description="Regulatory question to search or ask.")
    mode: Literal["search", "generate"] = Field(default="search", description="'search' (fast, default) or 'generate' (LLM).")
    top_k: int = Field(default=5, ge=1, le=10, description="Number of retrieved passages to return.")
    rerank: bool = Field(default=True, description="Enable cross-encoder reranking.")


@router.get("/status", response_model=RagStatusResponse)
def get_regulatory_status() -> RagStatusResponse:
    """Return live RAG index status and lazy-load states without loading models."""
    pipeline = _pipeline
    emb_loaded = bool(pipeline and pipeline.retriever.embedder.is_loaded)
    rerank_loaded = bool(pipeline and pipeline.reranker.is_loaded)
    gen_loaded = bool(pipeline and pipeline.generator.is_loaded)

    if not INDEX_METADATA_PATH.exists():
        return RagStatusResponse(
            status="index_missing",
            documents_indexed=0,
            chunks_indexed=0,
            embedding_dimension=None,
            embedding_model=EMBEDDING_MODEL_NAME,
            embedding_model_loaded=emb_loaded,
            reranker_model=RERANKER_MODEL_NAME,
            reranker_model_loaded=rerank_loaded,
            generation_model=GENERATION_MODEL_NAME,
            generation_model_loaded=gen_loaded,
            device="cpu",
            index_created_at=None,
            disclaimer=REGULATORY_DISCLAIMER,
        )

    try:
        meta = json.loads(INDEX_METADATA_PATH.read_text(encoding="utf-8"))
        chunks_indexed = int(meta.get("num_indexed_chunks", 0))
        emb_dim = meta.get("embedding_dimension")
        created_at = meta.get("created_at")
    except Exception as exc:
        logger.warning("Failed reading index metadata: %s", exc)
        return RagStatusResponse(
            status="index_missing",
            documents_indexed=0,
            chunks_indexed=0,
            embedding_dimension=None,
            embedding_model=EMBEDDING_MODEL_NAME,
            embedding_model_loaded=emb_loaded,
            reranker_model=RERANKER_MODEL_NAME,
            reranker_model_loaded=rerank_loaded,
            generation_model=GENERATION_MODEL_NAME,
            generation_model_loaded=gen_loaded,
            device="cpu",
            disclaimer=REGULATORY_DISCLAIMER,
        )

    docs_count = 0
    if CHUNK_MAPPING_PATH.exists():
        try:
            rows = json.loads(CHUNK_MAPPING_PATH.read_text(encoding="utf-8"))
            docs_count = len({r.get("document_name") for r in rows if r.get("document_name")})
        except Exception:
            docs_count = 0

    return RagStatusResponse(
        status="ready",
        documents_indexed=docs_count,
        chunks_indexed=chunks_indexed,
        embedding_dimension=emb_dim,
        embedding_model=meta.get("model_name", EMBEDDING_MODEL_NAME),
        embedding_model_loaded=emb_loaded,
        reranker_model=RERANKER_MODEL_NAME,
        reranker_model_loaded=rerank_loaded,
        generation_model=GENERATION_MODEL_NAME,
        generation_model_loaded=gen_loaded,
        device="cpu",
        index_created_at=created_at,
        disclaimer=REGULATORY_DISCLAIMER,
    )


@router.get("/documents", response_model=List[RagDocumentInfo])
def list_regulatory_documents() -> List[RagDocumentInfo]:
    """List indexed official regulatory documents with metadata and chunk counts."""
    if not CHUNK_MAPPING_PATH.exists():
        return []

    chunk_counts: dict[str, int] = {}
    doc_meta: dict[str, dict] = {}
    try:
        rows = json.loads(CHUNK_MAPPING_PATH.read_text(encoding="utf-8"))
        for r in rows:
            name = r.get("document_name")
            if not name:
                continue
            chunk_counts[name] = chunk_counts.get(name, 0) + 1
            if name not in doc_meta:
                doc_meta[name] = {
                    "document_type": r.get("document_type"),
                    "year": r.get("year"),
                }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read chunk mapping: {exc}")

    # Enrich with total_pages and extraction_status from ingestion_report.json when present
    report_by_doc: dict[str, dict] = {}
    if INGESTION_REPORT_PATH.exists():
        try:
            report = json.loads(INGESTION_REPORT_PATH.read_text(encoding="utf-8"))
            for d in report.get("documents", []):
                report_by_doc[d["document_name"]] = d
        except Exception:
            pass

    results: List[RagDocumentInfo] = []
    for name in sorted(chunk_counts.keys()):
        rep = report_by_doc.get(name, {})
        meta = doc_meta.get(name, {})
        results.append(
            RagDocumentInfo(
                document_name=name,
                document_type=rep.get("document_type") or meta.get("document_type"),
                year=rep.get("year") if rep.get("year") is not None else meta.get("year"),
                total_pages=rep.get("total_pages"),
                indexed_chunks=chunk_counts[name],
                extraction_status=rep.get("extraction_status"),
            )
        )
    return results


@router.post("/ask", response_model=RAGResponse)
async def ask_regulatory_assistant(payload: RegulatoryAskRequest) -> RAGResponse:
    """
    Search or generate grounded answers about Indian pharmaceutical disposal regulations.
    Uses thread offloading so FastAPI event loop remains responsive.
    Limits concurrent LLM generation to 1 request to prevent RAM exhaustion.
    """
    cleaned_question = payload.question.strip()
    if not cleaned_question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    pipeline = get_rag_pipeline()
    generate_answer = payload.mode == "generate"

    def _run_sync() -> RAGResponse:
        return pipeline.ask(
            question=cleaned_question,
            use_reranker=payload.rerank,
            generate_answer=generate_answer,
            top_k=payload.top_k,
        )

    try:
        if generate_answer:
            async with _generation_semaphore:
                return await asyncio.wait_for(
                    asyncio.to_thread(_run_sync),
                    timeout=GENERATION_TIMEOUT_SECONDS,
                )
        return await asyncio.wait_for(
            asyncio.to_thread(_run_sync),
            timeout=60.0,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"RAG index unavailable: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=(
                "Request timed out during CPU processing. "
                "Try Fast Search mode for instant retrieved evidence."
            ),
        )
    except Exception as exc:
        logger.exception("Regulatory RAG error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Regulatory assistant error: {exc}")
