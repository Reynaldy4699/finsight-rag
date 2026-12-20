# FinSight RAG — Enterprise Banking & Fintech Document Intelligence + Evaluation Suite

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-0D9488?logo=githubpages&logoColor=white)](https://reynaldy4699.github.io/finsight-rag/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React + TypeScript](https://img.shields.io/badge/React_19-TypeScript-2563EB?logo=react&logoColor=white)](https://react.dev)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

> **Live Interactive Demo:** [https://reynaldy4699.github.io/finsight-rag/](https://reynaldy4699.github.io/finsight-rag/) *(runs our Hybrid Search + Citation Inspector + Anti-Hallucination Guardrail + 15-Case Evaluation Dashboard directly in the browser!)*
>
> **Production-ready Retrieval-Augmented Generation (RAG) & LLM Ops platform** tailored for regulated **Banking & Fintech** workflows — featuring **Hybrid Search (BM25 + Dense Vector + Reciprocal Rank Fusion)**, **page-level clickable citations**, **strict anti-hallucination abstention guardrails**, **bilingual English/Indonesian financial query support**, and a **quantitative RAG Evaluation & A/B Benchmark Dashboard**.
>
> **Zero-friction setup:** Runs **100% out-of-the-box in Local Grounded Mode** (no paid API keys required to clone, run, or evaluate), with seamless one-env-var upgrade to **Google Gemini** (`gemini-2.0-flash` + `text-embedding-004`) or **OpenAI** (`gpt-4o-mini` + `text-embedding-3-small`).

---

## Business Problem

Credit analysts, relationship managers, and compliance officers in banks and fintechs routinely cross-reference hundreds of pages of **Annual Financial Reports**, **Credit Risk Underwriting SOPs**, and **AML/KYC Compliance Policies** (e.g., POJK / PPATK mandates).

Standard LLM chatbot wrappers fail in regulated financial environments because they:
1. **Hallucinate policy thresholds or financial ratios** when information is missing.
2. **Lack verifiable audit trails** (document name, exact page number, verbatim clause).
3. **Miss exact banking acronyms and numerical terms** (`NPL`, `CAR`, `DSR`, `LTKM`, `KJPP`, `SLIK Kol 1`) when relying solely on dense embeddings.
4. **Ship without quantitative evaluation**, leaving engineering teams blind to Faithfulness, Recall@K, MRR, latency, and token cost.

**FinSight RAG** solves all four gaps in a full-stack, auditable system.

---

## System Architecture

```mermaid
flowchart LR
    U[User / Analyst\nReact + TypeScript UI] -->|Upload PDF / TXT / MD| ING[Structure-Aware Parser\nPage + Section + Overlap Chunker]
    ING --> BM25[(Sparse Index\nBM25Okapi)]
    ING --> VEC[(Dense Vector Index\nLocal LSA+Subword / Gemini / OpenAI)]

    U -->|EN / ID Banking Query| QEXP[Financial Tokenizer &\nBilingual ID-EN Synonym Expansion]
    QEXP --> BM25
    QEXP --> VEC

    BM25 --> RRF[Reciprocal Rank Fusion\n+ Calibrated Confidence Score]
    VEC --> RRF

    RRF --> GATE{Anti-Hallucination\nConfidence Gate}
    GATE -->|Score < Threshold| ABST[Grounded Abstention\nRefuse Outside Sources]
    GATE -->|Score >= Threshold| GEN[Pluggable Generator\nLocal Extractive / Gemini / OpenAI]

    GEN --> EVAL[Real-Time Evaluator\nFaithfulness · Relevance · Citations · Cost]
    ABST --> EVAL
    EVAL -->|Cited Answer + Telemetry| U
```

---

## Key Engineering Highlights

| Capability | Implementation Details |
|---|---|
| **Hybrid Retrieval (RRF)** | Combines **BM25Okapi** sparse matching (exact acronyms/numbers) with **Dense Semantic Vectors** (L2-normalized LSA + subword n-grams locally, or Gemini/OpenAI embeddings) via **Reciprocal Rank Fusion** (`k=60`, configurable `alpha`). |
| **Structure-Aware PDF Chunking** | Extracts PDF text page-by-page (`pypdf`), re-joins wrapped PDF lines to avoid mid-sentence cuts, detects section headers, and builds overlapping chunks (`650` chars / `100` overlap) with page metadata. |
| **Anti-Hallucination Guardrail** | Calibrated confidence scoring checks dense similarity, BM25 evidence, and lexical coverage. Out-of-scope queries cleanly abstain instead of fabricating facts. |
| **Bilingual Banking Support** | Financial synonym expansion bridges Bahasa Indonesia and English queries (e.g., *batas maksimal DSR*, *pelaporan LTKM ke PPATK*, *laba bersih*) against English/bilingual policy corpora. |
| **Quantitative RAG Evaluation** | Built-in **15-case Banking Golden Dataset** (12 factual queries + 3 adversarial out-of-scope traps) with live **A/B Retrieval Comparison (`BM25` vs `Vector` vs `Hybrid RRF`)**, measuring Recall@K, MRR, Faithfulness, Answer Relevance, Fact Match, Abstention Accuracy, P95 Latency, and FinOps Cost per 1K queries. |
| **Interactive Citation Inspector** | Clicking any inline `[1]` badge highlights the verbatim passage, source PDF, page number, section heading, and individual **BM25 / Vector / RRF** score breakdown bars. |

---

## Evaluation Metrics (Verified Benchmark)

Evaluated on the bundled 3-document Banking & Fintech PDF corpus (**15 golden cases**: 4 Annual Report, 5 Credit Risk SOP, 3 AML/KYC Policy including Indonesian queries, and 3 Adversarial out-of-scope queries) at `Top-K = 5`, `Abstention Threshold = 0.35` (Local Grounded Mode):

| Retrieval Strategy | Overall Pass Rate | Recall@5 | MRR | Faithfulness | Fact Match | Answer Relevance | Abstention Accuracy | Avg Latency | Cost / 1K Queries |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BM25 Sparse** | 100.0% | 100.0% | 1.000 | 100.0% | 93.1% | 89.6% | 100.0% | 2.35 ms | \$0.000 |
| **Dense Vector** | 100.0% | 100.0% | 1.000 | 100.0% | 95.8% | 87.2% | 100.0% | 2.58 ms | \$0.000 |
| **Hybrid RRF (Default)** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **93.1%** | **88.8%** | **100.0%** | **2.95 ms** | **\$0.000** |

> All 7 automated integration & guardrail tests pass via `pytest backend/tests -v`. You can re-run the benchmark live anytime from the **Evaluation Studio** tab or `POST /api/eval/compare`.

---

## Pre-Loaded Banking & Fintech Corpus (`sample_docs/`)

Generated reproducibly via `python scripts/generate_sample_pdfs.py`:
1. **`Bank_Nusantara_Annual_Report_2025.pdf`** (4 pages) — Audited FY2025 financials (Net Profit Rp 18.42T, NIM 5.42%, NPL Gross 2.15%, CAR 22.84%, CASA 68.4%, NusaPay digital metrics, FY2026 AI CapEx & Green Financing guidance).
2. **`Credit_Risk_Underwriting_SOP_v3.2.pdf`** (4 pages) — Retail KTA eligibility, SLIK Kol 1 gate, DSR caps (40% retail / 50% Priority), KPR LTV tiers, KJPP appraisal threshold (> Rp 2.5B), 4-tier Delegation of Authority matrix & SLAs, EWS triggers, and restructuring rules.
3. **`AML_KYC_Compliance_Policy_2025.pdf`** (4 pages) — POJK No. 8/2023 alignment, Dukcapil biometric e-KYC (98.5% threshold), High/Medium/Low risk refresh cycles, PEP & Beneficial Ownership (>= 25%), CTR/LTKT (>= Rp 500M) & STR/LTKM (3 working days to PPATK), sanctions screening, and 5-year record retention.

---

## Quickstart

### Option 1: Local Development (No API Key Needed)

**1. Backend (FastAPI)**
```bash
python -m venv backend/.venv

# Windows PowerShell
backend\.venv\Scripts\Activate.ps1
# macOS / Linux
# source backend/.venv/bin/activate

pip install -r backend/requirements.txt

# Start API server (auto-indexes sample_docs/ on startup)
cd backend
uvicorn app.main:app --reload --port 8000
```
Interactive OpenAPI Swagger docs will be available at `http://localhost:8000/docs`.

**2. Frontend (React + TypeScript + Vite)**
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser.

### Option 2: Enable Cloud LLM & Cloud Embeddings (Optional)

Copy `.env.example` to `.env` and add either key:
```env
LLM_PROVIDER=auto
EMBEDDING_PROVIDER=auto
GEMINI_API_KEY=your_gemini_api_key_here
# or
OPENAI_API_KEY=your_openai_api_key_here
```

### Option 3: Docker Compose
```bash
docker compose up --build
```
- Frontend UI: `http://localhost:5173`
- Backend API: `http://localhost:8000/docs`

---

## Running Tests

```bash
# Backend unit & integration tests (Windows PowerShell)
$env:PYTHONPATH="backend"; backend\.venv\Scripts\pytest.exe backend\tests -v

# macOS / Linux
PYTHONPATH=backend pytest backend/tests -v

# Frontend TypeScript & production bundle verification
cd frontend && npm run build
```

---

## REST API Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/status` | Active provider, model, embedding engine, index & session stats |
| `GET` | `/api/documents` | List all indexed documents with page, chunk, and token counts |
| `GET` | `/api/documents/{doc_id}/chunks` | Inspect structure-aware chunks for a specific document |
| `POST` | `/api/documents/upload` | Upload & index a `.pdf`, `.txt`, or `.md` file |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document and rebuild the hybrid index |
| `POST` | `/api/documents/reset-samples` | Restore the default 3-PDF banking corpus |
| `POST` | `/api/query` | Run Hybrid/Vector/BM25 RAG query with citations & live metrics |
| `POST` | `/api/eval/run` | Execute the 15-case Banking Golden Dataset benchmark |
| `POST` | `/api/eval/compare` | Run side-by-side A/B benchmark across BM25, Vector, and Hybrid RRF |
| `GET` | `/api/telemetry` | Fetch live session query observability logs |

---

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # FastAPI REST endpoints
│   │   ├── core/config.py         # Pydantic settings & FinOps token pricing
│   │   ├── models/schemas.py      # Pydantic v2 data contracts
│   │   ├── services/
│   │   │   ├── ingestion.py       # PDF/MD/TXT parser & structure-aware chunker
│   │   │   ├── retrieval.py       # BM25 + Dense Vector + RRF + bilingual synonyms
│   │   │   ├── llm.py             # Grounded generator (Local / Gemini / OpenAI) + guardrail
│   │   │   ├── evaluator.py       # Faithfulness, Relevance, Recall@K, MRR, Abstention
│   │   │   └── rag_pipeline.py    # Central orchestrator, persistence & telemetry
│   │   └── main.py                # FastAPI app & lifespan auto-indexer
│   ├── eval/golden_dataset.json   # 15-case Banking & Adversarial evaluation benchmark
│   ├── tests/test_rag_pipeline.py # Automated pytest suite
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.ts          # Typed API client
│   │   ├── components/
│   │   │   ├── ChatWorkspace.tsx      # Grounded Q&A + clickable Citation Inspector
│   │   │   ├── KnowledgeBase.tsx      # Drag-and-drop uploader + Chunk Explorer
│   │   │   ├── EvaluationDashboard.tsx# Recharts A/B benchmarks + Audit Table
│   │   │   └── ArchitectureView.tsx   # Pipeline diagram + Live Session Telemetry
│   │   ├── types/rag.ts
│   │   └── App.tsx
│   ├── Dockerfile
│   └── nginx.conf
├── sample_docs/                   # 3 multi-page Banking & Fintech PDFs
├── scripts/generate_sample_pdfs.py
├── .github/workflows/ci.yml       # Automated GitHub Actions CI
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Tech Stack

- **Backend & AI/ML:** Python 3.10+, FastAPI, Pydantic v2, `pypdf`, `rank-bm25`, `scikit-learn` (TF-IDF + TruncatedSVD dense projections), `numpy`, `httpx`, `pytest`
- **Cloud LLM & Embedding Adapters (Optional):** Google Gemini API (`gemini-2.0-flash`, `text-embedding-004`), OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`)
- **Frontend:** React 19, TypeScript, Vite 6, Tailwind CSS v4, Recharts, Lucide React
- **DevOps:** Docker, Docker Compose, Nginx reverse proxy, GitHub Actions CI
