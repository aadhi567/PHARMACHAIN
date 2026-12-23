"""Configuration and path resolution for the PharmaGuard RAG module."""

from pathlib import Path

# Resolve paths relative to project root (PHARMACHAIN/)
# backend/app/rag/config.py -> parents[3] == PHARMACHAIN/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_PDF_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
INDEX_DIR: Path = DATA_DIR / "index"
EVAL_DIR: Path = DATA_DIR / "eval"

CHUNKS_OUTPUT_PATH: Path = PROCESSED_DIR / "chunks.jsonl"
INGESTION_REPORT_PATH: Path = PROCESSED_DIR / "ingestion_report.json"

# Chunking parameters (approx. token counts)
TARGET_CHUNK_TOKENS: int = 350
MIN_CHUNK_TOKENS: int = 40
MAX_CHUNK_TOKENS: int = 400
CHUNK_OVERLAP_TOKENS: int = 50

# Page quality thresholds
EMPTY_PAGE_CHAR_THRESHOLD: int = 20
SCANNED_PAGE_CHAR_THRESHOLD: int = 60
LOW_TEXT_CHAR_THRESHOLD: int = 120
BAD_CHAR_RATIO_THRESHOLD: float = 0.05

# Repetitive header/footer detection
HEADER_FOOTER_MIN_PAGES: int = 3
HEADER_FOOTER_REPEAT_RATIO: float = 0.40
HEADER_FOOTER_EDGE_LINES: int = 3

# Stage 2: Embedding & Retrieval paths
EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM: int = 384
EMBEDDING_MAX_SEQ_LENGTH: int = 512
EMBEDDING_BATCH_SIZE: int = 32
BGE_QUERY_INSTRUCTION: str = "Represent this sentence for searching relevant passages: "

FAISS_INDEX_PATH: Path = INDEX_DIR / "faiss.index"
BM25_CORPUS_PATH: Path = INDEX_DIR / "bm25_corpus.json"
CHUNK_MAPPING_PATH: Path = INDEX_DIR / "chunk_mapping.json"
INDEX_METADATA_PATH: Path = INDEX_DIR / "index_metadata.json"

RRF_K: int = 60
DEFAULT_CANDIDATE_K: int = 20
DEFAULT_TOP_K: int = 5

# Stage 4: Cross-Encoder Reranking
RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_MAX_LENGTH: int = 512

# Stage 5: Grounded LLM Answer Generation
GENERATION_MODEL_NAME: str = "Qwen/Qwen2.5-1.5B-Instruct"
FALLBACK_GENERATION_MODEL_NAME: str = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_CONTEXT_TOKENS: int = 950
MAX_EVIDENCE_FOR_GENERATION: int = 3
MAX_NEW_TOKENS: int = 280
ABSTENTION_TEXT: str = "Not found in the rules"
REGULATORY_DISCLAIMER: str = (
    "AI-assisted regulatory lookup. Verify the cited official documents before making compliance decisions."
)

# Provisional evidence thresholds (to be calibrated on labelled tuning data)
PROVISIONAL_MIN_DENSE_SCORE: float = 0.45
PROVISIONAL_MIN_RERANK_LOGIT: float = -6.0

# API concurrency / timeout guardrails
GENERATION_TIMEOUT_SECONDS: float = 420.0
