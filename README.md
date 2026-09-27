# AI-Powered Personalized Diet Plan Generator

A clinical-grade, AI-driven nutrition platform that analyzes patient medical reports (PDF & images), extracts lab values using vision-language models, aggregates health states across multi-document histories, grounds recommendations in a curated clinical nutrition knowledge store (RAG) and live PubMed literature, generates personalized 7-day meal plans, and enforces dual-layer safety guardrails with deterministic clinical validation.

---

## Key Features

- **Vision-Model OCR & Structured Extraction**: Multi-threaded OCR using `Llama 4 Scout` (with fallback to `Llama 4 Maverick`) coupled with LLM JSON extraction (`Kimi K2`, fallback `Llama 4 Scout`) and Pydantic validation.
- **Multi-Document Aggregation & Trend Analysis**: Chronological test merging, automated trend calculation (`improving`, `worsening`, `stable`), chronic condition detection (≥2 reports spanning ≥30 days), and conflict resolution (>5% test divergence).
- **RAG Knowledge Store (ChromaDB + FAISS)**: Multi-collection vector store (`medical_guidelines`, `who_nih_data`, `pubmed_articles`, `patient_sessions`) powered by `sentence-transformers/all-MiniLM-L6-v2` dense embeddings, grounding diet plans in 23 clinical guideline documents and official WHO/NIH reference datasets.
- **Live Medical Literature Search (PubMed)**: Real-time query generation against the NCBI PubMed E-utilities API for peer-reviewed studies matching patient conditions, with disk caching in `data/web_cache/`.
- **Dynamic Context-Aware Diet Generation**: Evidence-backed prompt builder incorporating demographics, lab trends, chronic flags, medication-diet interactions, and patient preferences (diet type, cuisine, 2/3/5 meal frequency, calorie targets, allergies, budget tiers), synthesized via `Llama 3.3 70B` (fallback `Qwen 3 32B`).
- **Dual-Layer Safety & Deterministic Clinical Validation**:
  - *Safety Guardrails*: Checks for caloric floors, macronutrient extremes, and critical drug-nutrient contraindications (Warfarin, Statins, ACE inhibitors, Metformin, Lithium).
  - *Deterministic Output Validator*: 950+ lines of rule-based validation checking meals against official WHO, NIH, ADA (2024), KDIGO (2024), and AHA/ACC clinical thresholds.
- **RAG-Powered AI Chat Assistant**: Conversational health assistant grounded in the patient's uploaded medical records, lab findings, and clinical guidelines.
- **Asynchronous Background Task Queue**: Non-blocking SQLite task queue (`queued`, `processing`, `complete`, `failed`) for long-running workflows with progress polling.
- **Production Hardening & Security**: API key authentication (`X-API-Key`), request-level payload size enforcement (`MAX_REQUEST_SIZE_MB`), configurable CORS allowlists, and automatic session TTL cleanup.
- **Modern React Frontend**: Clean, responsive Vite + React 18 UI for document upload, lab report review, customizable meal plans with dynamic regeneration, and real-time AI health chat.

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend Framework** | FastAPI 0.115+, Uvicorn | High-performance asynchronous REST API |
| **Frontend** | React 18, Vite 5 | Single-page application with modular tabs |
| **LLM Provider** | Groq SDK | Fast LLM inference with automated fallbacks |
| **Primary LLMs** | `llama-3.3-70b-versatile`<br>`moonshotai/kimi-k2-instruct`<br>`meta-llama/llama-4-scout-17b-16e-instruct` | Diet generation, chat, structured extraction, vision OCR |
| **Fallback LLMs** | `qwen/qwen3-32b`<br>`meta-llama/llama-4-maverick-17b-128e-instruct` | Automatic fallback on rate-limits or service disruptions |
| **Vector Database** | ChromaDB (`data/chromadb/`) | Persistent vector database for guidelines, WHO/NIH datasets, PubMed cache, and patient sessions |
| **Alternative Vector Index** | FAISS (`faiss-cpu`) | Fast vector indexing utility for offline knowledge base search |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Dense vector embeddings (384 dimensions) for semantic retrieval |
| **External APIs** | NCBI PubMed E-utilities API | Real-time retrieval of peer-reviewed clinical research studies |
| **OCR & Document Parsing** | Vision LLMs, `pypdfium2`, Pillow | Multi-page PDF-to-image conversion and vision-based text extraction |
| **Relational Storage** | SQLite (WAL mode) | Persistent storage for sessions, documents, diet results, and background tasks |
| **Validation & Schemas** | Pydantic v2 | Strict request/response payload validation and schema modeling |

---

## End-to-End Pipeline Architecture

```
[ Patient Reports (PDF/Image) ]
               │
               ▼
   [ 1. Ingestion & Validation ] ──► SHA-256 deduplication & pypdfium2 image conversion
               │
               ▼
   [ 2. Parallel Vision OCR ]    ──► Groq Vision LLM (Llama 4 Scout / Maverick)
               │
               ▼
   [ 3. Classification & Extr. ] ──► Kimi K2 structured extraction + Deterministic BMI calculation
               │
               ▼
   [ 4. Multi-Doc Aggregation ]  ──► Chronological merging, trend analysis, chronic condition flags
               │
               ├─────────────────────────────────────────┐
               ▼                                         ▼
   [ 5. Patient Session Indexing ]           [ 6. Dual Context Retrieval ]
   (ChromaDB: patient_sessions)              ├── Local RAG (23 Guidelines + WHO/NIH Data)
               │                             └── Live Web Search (PubMed E-utilities API)
               │                                         │
               └────────────────────┬────────────────────┘
                                    ▼
                     [ 7. Prompt Builder & Generation ]
                     (Dynamic schemas, budget tiers, preferences → Llama 3.3 70B)
                                    │
                                    ▼
                     [ 8. Dual Safety & Validation ]
                     ├── Rule-based safety guardrails (drug-nutrient interactions)
                     └── Deterministic output validator (WHO/NIH clinical thresholds)
                                    │
                                    ▼
                     [ 9. Background Task & Storage ]
                     (SQLite WAL persistence, session TTL, polling endpoints)
                                    │
                                    ▼
                     [ 10. Delivery & AI Chat ]
                     ├── Interactive React UI (Upload, Labs, Meal Plan, Customization)
                     └── RAG-powered Chat Assistant (Session data + clinical context)
```

---

## Project Structure

```
diet_plan/
├── main.py                          # FastAPI application entry-point & startup preloader
├── config/
│   └── settings.py                  # Centralized configuration loaded from environment
├── api/
│   ├── dependencies.py              # API key auth, payload size limiter, preference parser
│   └── routers/
│       ├── health.py                # GET /health, RAG/Knowledge Store/PubMed diagnostics
│       ├── reports.py               # POST /api/v1/process-report(s)
│       ├── diet.py                  # POST /api/v1/generate-diet-plan
│       ├── tasks.py                 # POST /api/v1/tasks/*, GET /api/v1/tasks/{task_id}
│       └── chat.py                  # POST /api/v1/chat (AI Chat Assistant)
├── modules/
│   ├── bmi.py                       # Deterministic BMI calculation & WHO categorization
│   ├── chat.py                      # RAG-powered AI chat assistant engine
│   ├── diet_generator.py            # LLM diet generation with model retry & fallbacks
│   ├── diet_prompt_builder.py       # Evidence-backed prompt building & schema dynamic slots
│   ├── document_classifier.py       # Rule-based medical document classifier
│   ├── health_state_aggregator.py   # Multi-report deduplication, trends, chronic flags
│   ├── knowledge_store.py           # Unified ChromaDB vector store (4 collections)
│   ├── ocr.py                       # Multi-threaded vision model OCR
│   ├── output_validator.py          # Deterministic clinical threshold validator (WHO/NIH)
│   ├── pdf_to_image.py              # Multi-page PDF & image rendering via pypdfium2
│   ├── rag.py                       # FAISS-based vector retrieval module
│   ├── safety_guardrails.py         # Drug-nutrient & caloric safety checks
│   ├── structured_extraction.py     # LLM JSON extraction with schema enforcement
│   └── web_retrieval.py             # Live PubMed API literature retrieval & caching
├── schemas/
│   └── models.py                    # Pydantic request, response, and task models
├── services/
│   ├── database.py                  # SQLite schema, session CRUD, and task queue
│   ├── diet_service.py              # Diet generation, safety, and validation orchestration
│   ├── file_service.py              # File validation, hashing, and temporary disk cleanup
│   └── report_service.py            # Ingestion, OCR, extraction, and ChromaDB session indexing
├── data/
│   ├── chromadb/                    # Persistent ChromaDB vector database
│   ├── diet_plan.db                 # SQLite database (sessions, documents, tasks)
│   ├── faiss_index/                 # Pre-built FAISS index vectors and chunk pickle
│   ├── knowledge_base/              # 23 curated medical nutrition guideline documents (.md)
│   ├── web_cache/                   # Cached PubMed search queries and article abstracts
│   └── who_nih_datasets/            # Official WHO/NIH reference intake datasets (.md)
├── scripts/
│   └── index_knowledge_base.py      # CLI script to build and verify FAISS vector index
├── frontend/
│   ├── index.html                   # HTML entry point
│   ├── package.json                 # Frontend dependencies (React 18, Vite 5)
│   ├── vite.config.js               # Dev server proxy configuration
│   └── src/
│       ├── App.jsx                  # Root layout and global session state machine
│       ├── api.js                   # Client API methods & proxy key injection
│       ├── index.css                # Custom styling system
│       └── components/
│           ├── Sidebar.jsx          # Tab navigation & active session indicator
│           ├── UploadTab.jsx        # Drag-and-drop document upload with validation
│           ├── LabTab.jsx           # Extracted lab tests, normal ranges, and trends
│           ├── DietTab.jsx          # 7-day meal plan view, filters & regeneration
│           └── ChatTab.jsx          # Interactive AI chat interface
├── tests/
│   └── test_dependencies.py         # Dependency, API key, and payload size unit tests
├── .github/workflows/
│   └── ci.yml                       # GitHub Actions CI (backend smoke tests + frontend build)
├── requirements.txt                 # Backend Python dependencies
└── .env.example                     # Environment template with all configuration flags
```

---

## Quick Start

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.11/3.13)
- Node.js 18+ & npm
- A free [Groq API Key](https://console.groq.com/)
- *(Optional)* A free [NCBI PubMed API Key](https://www.ncbi.nlm.nih.gov/account/) (increases rate limit from 3 to 10 req/s)

### 2. Backend Installation

```bash
# Clone the repository
git clone https://github.com/sathishreddy16/diet-plan-generator.git
cd diet-plan-generator

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy the example environment file and configure your API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```ini
GROQ_API_KEY=gsk_your_groq_api_key_here
APP_ENV=development
API_KEY=                     # Leave blank in development, set in production
PRELOAD_INDEX_ON_STARTUP=true
```

### 4. Vector Knowledge Base Setup

On application startup, when `PRELOAD_INDEX_ON_STARTUP=true`, the system automatically downloads `sentence-transformers/all-MiniLM-L6-v2` and indexes the 23 guideline documents into ChromaDB.

Alternatively, you can manually build the FAISS index using the CLI script:
```bash
python scripts/index_knowledge_base.py --stats
python scripts/index_knowledge_base.py --force
```

### 5. Running the Application

**Run the FastAPI Backend:**
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
- Swagger API Docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

**Run the React Frontend:**
```bash
cd frontend
npm install
npm run dev
```
- Open browser at `http://localhost:3000` (or the port indicated by Vite).

---

## API Reference

### Health & Diagnostics

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Basic service health check & version probe |
| `GET` | `/rag/status` | FAISS RAG index statistics and vector count |
| `POST` | `/rag/rebuild` | Force re-index the knowledge base into FAISS |
| `GET` | `/knowledge-store/status` | ChromaDB collection statistics (guidelines, WHO/NIH, PubMed, patient data) |
| `POST` | `/knowledge-store/rebuild` | Force rebuild all ChromaDB knowledge collections |
| `POST` | `/knowledge-store/index-who-nih` | Index official WHO/NIH reference datasets into ChromaDB |
| `GET` | `/web-retrieval/cache-stats` | PubMed disk cache size and query count |
| `POST` | `/web-retrieval/clear-cache` | Flush the PubMed web retrieval disk cache |

### Report Processing & Analysis

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/process-report` | Process a single medical report (OCR + structured extraction) |
| `POST` | `/api/v1/process-reports` | Process multiple medical reports with multi-document aggregation |

### Diet Plan Generation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/generate-diet-plan` | Synchronous execution: multi-report processing + diet plan generation |

### Background Tasks (Async Execution)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/tasks/process-reports` | Submit multi-report processing as an asynchronous background task |
| `POST` | `/api/v1/tasks/generate-diet-plan` | Submit full pipeline as an asynchronous background task |
| `POST` | `/api/v1/tasks/regenerate-diet-plan` | Re-generate diet plan with new preferences from existing aggregated results |
| `GET` | `/api/v1/tasks/{task_id}` | Poll background task status (`queued`, `processing`, `complete`, `failed`) |

### Conversational AI Chat

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/chat` | AI health assistant answering patient queries using session-scoped RAG |

---

## Clinical Knowledge Base & Guidelines

The local knowledge store includes 23 evidence-based medical nutrition guidelines in `data/knowledge_base/`:
- **Cardiovascular**: `cardiovascular_nutrition.md`, `acc_aha_cardiovascular_guidelines.md`
- **Diabetes & Metabolic**: `diabetes_nutrition.md`, `ada_diabetes_standards.md`, `pcos_metabolic_syndrome.md`
- **Renal & Hepatic**: `kidney_nutrition.md`, `kdigo_kidney_guidelines.md`, `liver_nutrition.md`
- **Hematology & Micronutrients**: `anemia_hematology_nutrition.md`, `vitamin_micronutrient_nutrition.md`, `electrolyte_mineral_nutrition.md`
- **Specialty Care**: `cancer_nutrition_support.md`, `gastrointestinal_nutrition.md`, `autoimmune_inflammatory_nutrition.md`, `bone_musculoskeletal_nutrition.md`, `mental_health_brain_nutrition.md`, `respiratory_surgical_nutrition.md`
- **Regional & Demographic**: `indian_food_composition.md`, `who_icmr_dietary_guidelines.md`, `lifecycle_pediatric_geriatric.md`, `special_populations.md`
- **Drug-Nutrient Interactions**: `drug_nutrient_interactions.md`

Supplemented by official reference standards in `data/who_nih_datasets/`:
- `who_dietary_guidelines_official.md`
- `nih_dietary_reference_intakes.md`
- `condition_dietary_thresholds.md`

---

## Security & Production Hardening

- **API Authentication**: When `APP_ENV=production`, all API routes require the `X-API-Key` header matching `API_KEY`.
- **Payload Size Protection**: Request headers are checked against `MAX_REQUEST_SIZE_MB` to immediately reject oversized payloads before disk or memory processing.
- **Strict CORS Control**: `CORS_ORIGINS` restricts access to trusted front-end domains in production.
- **Session Lifecycle & Privacy**: Uploaded medical files are processed in memory and cleaned up immediately after session creation. Database records expire after `SESSION_TTL_HOURS` (default 72h).

---

## License

This project is licensed under the MIT License.
