# PharmaGuard — AI-Powered Pharmaceutical Waste Management and Regulatory Intelligence Platform

PharmaGuard tracks pharmaceutical batches from manufacture through retail expiry, reverse-logistics pickup, authorized destruction, and fraud anomaly detection — now enhanced with a **local, CPU-only, open-source Retrieval-Augmented Generation (RAG) Regulatory Intelligence module** grounded in official Indian pharmaceutical disposal regulations.

> **Disclaimer:** AI-assisted regulatory lookup. Verify the cited official documents before making compliance decisions.

---

## Problem Statement

1. **Reverse-chain compliance gap:** Expired and recalled medicines risk re-entering the supply chain without tamper-evident lifecycle tracking and verified destruction certificates.
2. **Regulatory lookup friction:** Compliance officers, retailers, and regulators must cross-reference dense Indian government gazettes, amendments, and CDSCO guidance documents (`BMW Rules 2016`, `2018/2019/2026 Amendments`, `CDSCO WI/01/DCC-P-25`) to determine proper segregation and disposal duties.

---

## Existing PharmaGuard Functionality

- **Role-based compliance workspaces:** `RETAILER`, `DISTRIBUTOR`, `MANUFACTURER`, `WASTE_FACILITY`, `REGULATOR`
- **Batch lifecycle & QR verification:** Registration, expiry tracking, return requests, pickup discrepancy checks, destruction certificates, and tamper alerts
- **ML Anomaly Detection:** `IsolationForest` supply-chain handoff anomaly scoring (`backend/app/services/ml_service.py`)
- **OCR Package Analysis:** Printed expiry vs database verification endpoints
- **Database:** SQLAlchemy ORM with SQLite default (`backend/pharmaguard.db`) and optional Supabase PostgreSQL support

---

## RAG Regulatory Intelligence Architecture

Built completely **without LangChain, paid APIs, or a dedicated GPU**.

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion & Indexing"]
        PDF["Official Regulatory PDFs<br/>(data/raw/*.pdf)"] --> PYMU["PyMuPDF 2.3 Extractor<br/>+ Table / TOC / Quality Filters"]
        PYMU --> CHUNK["Section-Aware Chunker<br/>(300–400 tokens, ~50 overlap)"]
        CHUNK --> JSONL["data/processed/chunks.jsonl"]
        JSONL --> BM25I["BM25Okapi Legal Tokenizer<br/>(data/index/bm25_corpus.json)"]
        JSONL --> EMB["BAAI/bge-small-en-v1.5<br/>(384-dim, normalized, CPU)"]
        EMB --> FAISSI["FAISS CPU IndexFlatIP<br/>(data/index/faiss.index)"]
    end

    subgraph Online["Online Query (/api/regulatory/ask)"]
        Q["User Question"] --> BM25S["BM25 Top-20"]
        Q --> DENSES["FAISS Dense Top-20"]
        BM25S --> RRF["Reciprocal Rank Fusion (k=60)"]
        DENSES --> RRF
        RRF --> CE["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
        CE --> MODE{"Mode"}
        MODE -->|"Fast Search (default)"| FAST["Original Source Excerpts<br/>+ Citations (~2s)"]
        MODE -->|"AI Assistant"| GEN["Qwen2.5-1.5B-Instruct<br/>(CPU, inference_mode)"]
        GEN --> VAL["Citation & Completeness Gate"]
        VAL -->|Verified| ANS["Cited Answer + [N] Sources"]
        VAL -->|Insufficient / Unverified| WARN["Abstain or Suppress<br/>+ Original Evidence"]
    end
```

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Backend** | FastAPI, Uvicorn, SQLAlchemy, Pydantic v2, PyTorch (CPU), Transformers, Sentence Transformers |
| **Retrieval & NLP** | `PyMuPDF==2.3`, `BAAI/bge-small-en-v1.5`, `faiss-cpu==1.16.1`, `rank-bm25==0.2.2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `Qwen/Qwen2.5-1.5B-Instruct` |
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind CSS 4, Lucide React, Recharts |

---

## Operating Modes

1. **Fast Search (default, `mode: "search"`):** Hybrid BM25 + FAISS + RRF + Cross-Encoder reranking. Returns ranked original source excerpts with section/page/year references in **~2 seconds** on CPU with no LLM invocation.
2. **AI Assistant (`mode: "generate"`):** Full grounded RAG pipeline using `Qwen/Qwen2.5-1.5B-Instruct` with strict claim-level citation rules, completeness checks, lazy loading, and single-request concurrency guard (`asyncio.Semaphore(1)`). Unverified or truncated answers are **suppressed** automatically with a warning, falling back to original retrieved evidence.

---

## Regulatory API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/regulatory/status` | Live index metadata, chunk count, embedding dim, lazy-load states |
| `GET` | `/api/regulatory/documents` | Indexed official documents with type, year, page count, chunk count |
| `POST` | `/api/regulatory/ask` | Search (`mode: "search"`) or grounded generation (`mode: "generate"`) |

Example request:
```json
{
  "question": "How should expired medicines be segregated?",
  "mode": "search",
  "top_k": 5,
  "rerank": true
}
```

---

## Installation & Setup

### 1. Backend Environment (Python 3.13.14 tested on Windows CPU)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
.\venv\Scripts\python.exe -m pip install -r requirements-rag.txt
```

### 2. Place Official Regulatory PDFs & Build Local Index

Place official PDFs in `data/raw/`, then run:

```powershell
.\venv\Scripts\python.exe .\scripts\ingest_docs.py
.\venv\Scripts\python.exe .\scripts\build_index.py
```

Models are downloaded automatically from Hugging Face and cached locally (not committed to Git):
- `BAAI/bge-small-en-v1.5` (~135 MB, rev `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`)
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB, rev `233902d25c440f23af6f7d6e94d2946bac0bee0a`)
- `Qwen/Qwen2.5-1.5B-Instruct` (~3.1 GB `bfloat16`, rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)

### 3. Frontend Setup

```powershell
cd frontend
npm install
npm run build
```

### 4. Launch Locally

Use `start_pharmaguard.bat`, or start in separate terminals:

```powershell
# Backend (http://127.0.0.1:8000)
cd backend
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Frontend (http://localhost:5173/regulatory-assistant)
cd frontend
npm run dev
```

---

## Measured Diagnostic Performance (CPU, Local)

> **Important:** These are diagnostic smoke-test measurements on 7 official PDFs (`147` pages → `251` substantive chunks). They are **not** formal labelled accuracy metrics.

- **Fast Search (default, `mode: "search"`):** `2.07 s` warm end-to-end via FastAPI (`32.93 ms` retrieval + `2,014.70 ms` cross-encoder reranking, `825.2 MB` RSS)
- **Index reload:** `91.94 ms`
- **Warm BM25 retrieval (avg):** `3.39 ms`
- **Warm FAISS dense retrieval (avg):** `17.73 ms`
- **Warm Hybrid RRF retrieval (avg):** `20.88 ms`
- **Warm Cross-Encoder reranking (top-20 → top-5):** `~1,796 ms`
- **Qwen2.5-1.5B-Instruct CPU (`bfloat16`) generation:** `~240–309 s` (before Stage 6 prompt trimming)
- **Peak process RSS (all 3 models loaded):** `~3.23 GB`

## Testing Results

- **RAG & Regulatory API tests (`pytest`):** `30 passed` (ingestion, embeddings/FAISS/BM25/RRF, evaluation metrics, reranking/generation/citation gates, FastAPI endpoints)
- **Existing PharmaGuard backend tests (`pytest`):** `18 passed` (`test_compliance.py` + `test_product_lifecycle.py`)
- **Frontend TypeScript + Vite build (`npm run build`):** Passed (`0` errors, `2.87 s`)

---

## Evaluation Methodology & Status

Evaluation script: `backend/scripts/evaluate_retrieval.py`  
Manual labelling helper: `backend/scripts/export_labelling_csv.py` → `data/eval/manual_labelling_20.csv`  
Failure analysis: `docs/errors.md`

- **Formal `Recall@1`, `Recall@5`, `MRR`:** **`PENDING`** (no fabricated questions or labels — `data/eval.jsonl` awaits manual labelling).
- Supports comparing `bm25`, `dense`, `hybrid`, and `hybrid_reranked` modes, excluding `answerable: false` items from recall/MRR.

---

## Known Limitations & Future Work

1. **CPU LLM latency:** Unquantized `bfloat16` 1.5B generation on CPUs without native BF16 AVX-512 is slow; **Fast Search** is the default interactive mode.
2. **Formal evaluation pending:** Populate `data/eval.jsonl` using `data/eval/manual_labelling_20.csv` to calibrate provisional abstention thresholds (`PROVISIONAL_MIN_DENSE_SCORE`, `PROVISIONAL_MIN_RERANK_LOGIT`).
3. **GGUF / INT4 quantization:** Future optimization with `llama.cpp` / ONNX / OpenVINO could cut CPU generation latency dramatically.
4. **Scanned PDF OCR:** Pages flagged as `likely_scanned` are logged and skipped rather than OCR'd in MVP.

---

## Security & Git Hygiene

`.gitignore` excludes `data/raw/*.pdf`, `data/processed/*`, `data/index/*`, `*.safetensors`, `*.bin`, `*.faiss`, `.env`, and model caches. Do not commit model weights, indexes, or secrets.
