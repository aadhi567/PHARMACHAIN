# Retrieval Failure Analysis (Diagnostic Observations)

> **Scope:** Qualitative diagnosis of Stage 2 smoke-test queries only. Formal quantitative metrics (`Recall@1`, `Recall@5`, `MRR`) are **pending** until `data/eval.jsonl` is manually labelled. No query-specific hardcoding or special cases are applied in the retriever.

## 1. Query: `Schedule III`

- **Observed rankings (Stage 2 smoke test):**
  - **BM25** ranked `BMWRules16318.pdf` p.2 (`NOTIFICATION`, 2018) #1, `BMW_Rules.pdf` p.18 (`STANDARDS FOR INCINERATION`, 2016) #2, and the canonical `BMW_Rules.pdf` p.21 (`Schedule III`, 2016) #3.
  - **Dense** ranked `BMW_Rules.pdf` p.12 (`SCHEDULE I`, 2016) #1, `BMWRules10519.pdf` p.1 (2019 amendment referencing Schedule III) #2, and `BMWRules19219.pdf` p.2 (2019 amendment referencing Schedule III) #3.
  - **Hybrid (RRF k=60)** ranked `BMWRules16318.pdf` p.2 #1, `BMWRules10519.pdf` p.1 #2, and `BMW_Rules.pdf` p.21 (`Schedule III`) #3.
- **Root causes:**
  1. **Cross-reference dilution (BM25):** Amendments frequently mention `"Schedule III"` inside short notification paragraphs, producing higher BM25 term density (shorter chunk length norm `b=0.75`) than the longer canonical `Schedule III` table (`385` tokens).
  2. **Structural similarity (Dense):** Embedding `SCHEDULE I` and `SCHEDULE III` yields high cosine proximity (`~0.70`) because both share boilerplate headers (`[See rules ...]`, `Sl. No.`, `Category/Authority`).
  3. **Missing heading boost:** Chunk text includes section headers inline, but neither BM25 nor dense indexing weights exact section-header matches separately from body mentions.
- **General mitigation (not yet implemented):** Optional cross-encoder reranking or separate metadata/heading field weighting in Stage 4+ (no hardcoded query rules).

## 2. Query: `responsibilities of manufacturers`

- **Observed rankings (Stage 2 smoke test):**
  - **BM25** correctly surfaced `Guidance document on disposal.pdf` p.8–9 (`OF THE EXPIRED /UNUSED DRUGS`, 2025, mentioning `"Manufacturers are required..."`) at **#1**.
  - **Dense** ranked `GuidelinesHealthcareWaste.pdf` healthcare facility responsibility sections (`p.54`, `p.44`, `p.43–44`) at #1–#3.
  - **Hybrid (RRF)** pulled `GuidelinesHealthcareWaste.pdf` healthcare facility chunks to #1–#3 because the manufacturer chunk didn't appear high enough in the dense top-20.
- **Root causes:**
  1. **Corpus skew:** `GuidelinesHealthcareWaste.pdf` (80 pages, 154+ chunks) has far more chunks containing `"responsibility"` / `"roles"` than `Guidance document on disposal.pdf` (18 pages, ~29 chunks).
  2. **Actor conflation (Dense):** `bge-small-en-v1.5` strongly captures the broad concept `"responsibilities"` in a medical-waste context and gives lower separation between `"healthcare facility"` vs `"manufacturer"` when the heading is noisy (`OF THE EXPIRED /UNUSED DRUGS` instead of `Stakeholder Responsibilities`).
- **General mitigation (not yet implemented):** Cross-encoder reranker (Stage 4+) or section-heading extraction improvements for multi-line wrapped headings.

## 3. Query: `biomedical waste segregation`

- **Observed rankings (Stage 2 smoke test):**
  - **BM25** ranked `GuidelinesHealthcareWaste.pdf` p.2 (a dotted Table-of-Contents page `..... 6`) at **#2**, and **Hybrid** carried it into **#3**.
- **Root cause:**
  - Table-of-Contents lines pack dense high-value topic keywords (`segregation`, `color coding`, `biomedical waste management`) in a short chunk, inflating both BM25 TF-IDF and dense similarity scores without providing actual regulatory instructions.
- **Fix applied in Stage 3:**
  - Added generic dotted-TOC line/page filtering (`DOTTED_TOC_LINE_RE`) in `backend/app/rag/ingestion.py` and rebuilt the corpus and index so TOC noise is removed without touching any substantive regulatory rule text.
