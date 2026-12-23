# Official Regulatory PDFs (`data/raw/`)

Regulatory PDFs are excluded from Git via `.gitignore` to keep the repository lightweight and respect official distribution sources.

To reproduce the local RAG knowledge base, download the official PDFs below into `data/raw/` using the expected filenames:

| Expected Filename | Document | Type | Official Source / Portal |
| --- | --- | --- | --- |
| `BMW_Rules.pdf` | Bio-Medical Waste Management Rules, 2016 | `rule` (2016) | https://cpcb.gov.in/uploads/Projects/Bio-Medical-Waste/Bio-medical_Waste_Management_Rules_2016.pdf |
| `BMWRules16318.pdf` | Bio-Medical Waste Management (Amendment) Rules, 2018 (G.S.R. 234(E), 16 March 2018) | `amendment` (2018) | https://cpcb.nic.in/bio-medical-waste-rules/ |
| `BMWRules19219.pdf` | Bio-Medical Waste Management (Amendment) Rules, 2019 (G.S.R. 129(E), 19 February 2019) | `amendment` (2019) | https://cpcb.nic.in/bio-medical-waste-rules/ |
| `BMWRules10519.pdf` | Bio-Medical Waste Management (Second Amendment) Rules, 2019 (10 May 2019) | `amendment` (2019) | https://cpcb.nic.in/bio-medical-waste-rules/ |
| `CxQ1bythSfDnTY2jSbIqvbArlplqN6Q6o86yKqjz.pdf` | Bio-Medical Waste Management Amendment Notification (17 April 2026) | `amendment` (2026) | https://cpcb.nic.in/bio-medical-waste-rules/ |
| `GuidelinesHealthcareWaste.pdf` | Guidelines for Management of Healthcare Waste as per BMW Rules, 2016 | `guidance` (2016) | https://cpcb.nic.in/ (Waste Management → Bio-Medical Waste) |
| `Guidance document on disposal.pdf` | CDSCO Guidance Document on Disposal of Expired/Unused Drugs (`WI/01/DCC-P-25`, May 2025) | `guidance` (2025) | https://cdsco.gov.in/ (Circulars / Notices) |

## Build the Local Knowledge Base

After placing the PDFs inside `data/raw/`:

```powershell
cd backend
.\venv\Scripts\python.exe .\scripts\ingest_docs.py
.\venv\Scripts\python.exe .\scripts\build_index.py
```

This generates:
- `data/processed/chunks.jsonl` (gitignored)
- `data/processed/ingestion_report.json` (gitignored)
- `data/index/faiss.index`, `bm25_corpus.json`, `chunk_mapping.json`, `index_metadata.json` (gitignored)
