"""Pydantic schemas for Stage 1 document ingestion and chunking."""

from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    document_name: str
    document_type: Optional[str] = None
    section: Optional[str] = None
    page_start: int
    page_end: int
    year: Optional[int] = None
    text: str
    token_count: int


class PageQualityRecord(BaseModel):
    page_number: int
    char_count: int
    image_count: int
    table_count: int = 0
    scripts_detected: List[str] = Field(default_factory=list)
    status: str  # "ok", "empty", "likely_scanned", "low_text", "corrupted_text", "extraction_error"
    issue: Optional[str] = None


class DocumentIngestionStats(BaseModel):
    document_name: str
    file_path: str
    file_size_bytes: int
    detected_title: Optional[str] = None
    document_type: Optional[str] = None
    year: Optional[int] = None
    amendment_date: Optional[str] = None
    total_pages: int
    extracted_pages: int
    failed_or_suspicious_pages: int
    flagged_pages: List[PageQualityRecord] = Field(default_factory=list)
    num_chunks: int
    duplicates_removed: int
    avg_chunk_tokens: float
    min_chunk_tokens: int
    max_chunk_tokens: int
    removed_headers_footers: List[str] = Field(default_factory=list)
    extraction_status: str  # "success", "partial", "failed"
    error: Optional[str] = None


class IngestionReport(BaseModel):
    generated_at: str
    raw_dir: str
    chunks_file: str
    total_documents: int
    total_pages: int
    total_extracted_pages: int
    total_failed_or_suspicious_pages: int
    total_chunks: int
    total_duplicates_removed: int
    execution_time_seconds: float
    documents: List[DocumentIngestionStats]


class IndexMetadata(BaseModel):
    model_name: str
    model_revision: Optional[str] = None
    embedding_dimension: int
    max_seq_length: int
    query_instruction: str
    num_indexed_chunks: int
    num_excluded_chunks: int = 0
    excluded_reasons: dict = Field(default_factory=dict)
    created_at: str
    corpus_checksum: str
    embedding_time_seconds: float
    indexing_time_seconds: float
    faiss_index_size_bytes: int
    bm25_corpus_size_bytes: int
    preprocessing_config: dict = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    rank: int
    chunk_id: str
    document_name: str
    document_type: Optional[str] = None
    section: Optional[str] = None
    page_start: int
    page_end: int
    year: Optional[int] = None
    text: str
    token_count: int
    retrieval_mode: str
    bm25_score: Optional[float] = None
    dense_score: Optional[float] = None
    rrf_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    pre_rerank_rank: Optional[int] = None


class RetrievalResponse(BaseModel):
    query: str
    mode: str
    top_k: int
    latency_ms: float
    results: List[RetrievalResult]


class CitationItem(BaseModel):
    citation_id: int
    document_name: str
    document_type: Optional[str] = None
    section: Optional[str] = None
    page_range: str
    year: Optional[int] = None
    supporting_excerpt: str
    chunk_id: str


class LatencyBreakdown(BaseModel):
    retrieval: float = 0.0
    reranking: float = 0.0
    generation: float = 0.0
    total: float = 0.0


class RAGResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    generation_status: str = "not_requested"  # not_requested | verified | abstained | suppressed_unverified | failed | timeout
    warning: Optional[str] = None
    disclaimer: str = "AI-assisted regulatory lookup. Verify the cited official documents before making compliance decisions."
    citations: List[CitationItem] = Field(default_factory=list)
    retrieved_passages: List[RetrievalResult] = Field(default_factory=list)
    retrieval_mode: str = "hybrid_reranked"
    embedding_model: str
    reranker_model: Optional[str] = None
    generation_model: Optional[str] = None
    invalid_citations_stripped: List[int] = Field(default_factory=list)
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)


class RagDocumentInfo(BaseModel):
    document_name: str
    document_type: Optional[str] = None
    year: Optional[int] = None
    total_pages: Optional[int] = None
    indexed_chunks: int
    extraction_status: Optional[str] = None


class RagStatusResponse(BaseModel):
    status: str  # "ready" | "index_missing"
    documents_indexed: int
    chunks_indexed: int
    embedding_dimension: Optional[int] = None
    embedding_model: str
    embedding_model_loaded: bool
    reranker_model: str
    reranker_model_loaded: bool
    generation_model: str
    generation_model_loaded: bool
    device: str = "cpu"
    index_created_at: Optional[str] = None
    disclaimer: str = "AI-assisted regulatory lookup. Verify the cited official documents before making compliance decisions."



