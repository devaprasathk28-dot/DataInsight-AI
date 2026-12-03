# DataInsight AI

### Enterprise Dataset Readiness, Health Profiling, Model Resilience & MLOps Intelligence Platform
**Release Candidate: `v1.0-RC`**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%200.141-009688.svg)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite%208-61DAFB.svg)](https://react.dev/)
[![Tailwind CSS v4](https://img.shields.io/badge/Styling-Tailwind%20CSS%20v4-38B2AC.svg)](https://tailwindcss.com/)
[![API Endpoints](https://img.shields.io/badge/REST%20API-340%20Endpoints-0F766E.svg)](#-system-architecture)
[![CLI Commands](https://img.shields.io/badge/CLI-211%20Subcommands-4338CA.svg)](#-entry-points--interfaces)
[![Frontend Tests](https://img.shields.io/badge/Frontend%20Tests-16%2F16%20Passing-success.svg)](#-testing--verification)

---

## Table of Contents

1. [Product Overview & Purpose](#-product-overview--purpose)
2. [Governing Scientific & Engineering Principles](#-governing-scientific--engineering-principles)
3. [System Architecture](#-system-architecture)
4. [Backend Layered Architecture & Subsystems](#-backend-layered-architecture--subsystems)
5. [Frontend SPA Architecture](#-frontend-spa-architecture)
6. [Data Flow & Persistence Architecture](#-data-flow--persistence-architecture)
7. [Platform Capabilities (6 Groups / 33 Tools)](#-platform-capabilities-6-groups--33-tools)
8. [Dataset Discovery Provider Boundaries](#-dataset-discovery-provider-boundaries)
9. [Project Repository Structure](#-project-repository-structure)
10. [Quickstart Installation & Execution](#-quickstart-installation--execution)
11. [Testing & Verification](#-testing--verification)
12. [Known Limitations & Boundaries](#-known-limitations--boundaries)
13. [Documentation Index](#-documentation-index)
14. [License & Contribution](#-license--contribution)

---

## 🌟 Product Overview & Purpose

Modern machine learning systems rarely fail solely from model architecture choices; they fail from unrecognized data defects and operational blind spots: silent distribution drift, target leakage, class imbalance, poor probability calibration, brittle behavior under perturbations, and disconnected governance workflows.

**DataInsight AI** is an end-to-end dataset intelligence, empirical ML evaluation, and model lifecycle governance platform. It unifies:
- **Multi-format dataset ingestion** with bounded previews and content-addressable SHA-256 versioning.
- **Automated quality scoring & prescriptive remediation** (0–100 Random Forest Quality Score, SHAP attributions, What-If simulations, Leakage Guardian, and multi-vector Drift Detection).
- **Problem-to-Algorithm intelligence** (problem formulation, data requirement specification, federated dataset discovery, and multi-criteria algorithm selection).
- **Model resilience & reliability** (out-of-distribution performance monitoring, 6-scenario stress benchmarking, cross-validation leaderboards, calibration diagnostics, and selective prediction).
- **Enterprise MLOps governance** (model lifecycle, change validation, fleet management, responsible AI risk audits, incident safety, resilience recovery, and crisis command).

---

## 🧭 Governing Scientific & Engineering Principles

1. **Explicit Distinction of Information Types**: Predicted quality scores, empirical cross-validation/stress metrics, rule-based recommendations, and deterministic observed facts are strictly separated in schemas, APIs, and UI views.
2. **Strict Non-Causal Grounding**: Distribution drift and observational feature changes are never presented as causal proofs of model failure without empirical evidence.
3. **Operator Agency & Fail-Closed Safety**:
   - Target columns are **never** auto-inferred or silently assigned; supervised tools require explicit operator selection.
   - Raw datasets are never mutated implicitly.
   - External dataset downloads are staged in isolation (`data/download_stages/`) and require explicit operator import.
   - Unsupported or gated external providers fail closed with direct canonical links.
4. **Clean-State Reproducibility**: Runtime SQLite databases and JSON state stores are excluded from version control and dynamically auto-initialized via `CREATE TABLE IF NOT EXISTS` on first startup.

---

## 🏗️ System Architecture

DataInsight AI follows a **decoupled client-server architecture** backed by a modular Python service layer, 36 specialized ML intelligence packages, and local SQLite + JSON + Joblib persistence.

```mermaid
flowchart TB
    subgraph Clients["Presentation & Client Layer"]
        SPA["React 19 SPA<br/>Vite 8 • Tailwind CSS v4 • Recharts<br/>Port 5173 (33 Tools / 6 Groups)"]
        CLI["Unified CLI Manager<br/>main.py (211 Subcommands)"]
        ST["Standalone Streamlit UI<br/>app.py (Port 8501)"]
    end

    subgraph API["API Gateway & Transport Layer"]
        FASTAPI["FastAPI ASGI Server (src/api.py)<br/>Uvicorn • Pydantic • CORS • 340 REST Endpoints<br/>Port 8000 (/api/health, /docs)"]
    end

    subgraph Services["Application Service & Orchestration Layer (src/services/)"]
        INGEST["MultiFormatIngestionEngine<br/>CSV, TSV, XLSX, Parquet, JSON, JSONL<br/>100 MB Quota • 50-Row Bounded Preview"]
        ORCH["WorkflowOrchestrator & Domain Services<br/>42 Domain Services + Download Staging"]
    end

    subgraph Engines["Domain Intelligence & ML Engines (src/ml/ & src/analyzers/)"]
        PROF["Data Profiling & Quality<br/>DatasetAnalyzer, QualityPredictor,<br/>DatasetDoctor, What-If, Leakage, Drift"]
        DISC["Discovery & Problem Intel<br/>ProblemIntel, DataRequirements,<br/>Discovery, Verification, Matching, Bundles"]
        EVAL["Evaluation & Resilience<br/>Experiments, Benchmarking, Calibration,<br/>Stress Perturbations, Selective Prediction, XAI"]
        DEC["Decision & Governance<br/>AlgoRegistry, PDA Matrix, AlgoDecision,<br/>Lifecycle, Change, Validation, Risk, Crisis"]
    end

    subgraph Providers["External Dataset Providers"]
        HF["Hugging Face Hub"]
        OPENML["OpenML"]
        KAGGLE["Kaggle (Auth Link Only)"]
        UCI["UCI Repo (Archive Link Only)"]
    end

    subgraph Storage["Persistence & Artifact Layer"]
        DB["SQLite Metadata Registries<br/>data/registry.db, model_lifecycle.db,<br/>pda.db, algorithm_*.db, model_*.db"]
        JSONSTORE["File-Backed JSON Stores<br/>data/experiments, governance, validations,<br/>model_change, risk_registries, outputs/model_fleets"]
        MODELS["Joblib Model Artifacts (models/*.pkl)<br/>Quality Regressor • Binary • Multiclass • Multilabel"]
        STAGING["Isolated Staging & Fixtures<br/>data/download_stages/ • data/synthetic_*.csv"]
    end

    SPA -->|REST / JSON| FASTAPI
    CLI --> Services
    CLI --> Engines
    ST --> Services
    ST --> Engines

    FASTAPI --> INGEST
    FASTAPI --> ORCH
    INGEST --> PROF
    ORCH --> PROF
    ORCH --> DISC
    ORCH --> EVAL
    ORCH --> DEC

    DISC -->|HTTPS / Offline Fixtures| Providers
    DISC --> STAGING

    PROF --> MODELS
    PROF --> DB
    EVAL --> JSONSTORE
    EVAL --> DB
    DEC --> DB
    DEC --> JSONSTORE
```

---

## ⚙️ Backend Layered Architecture & Subsystems

The backend (`src/`, **556 Python modules**) is organized into four strict architectural layers:

### 1. Entry Points & Interfaces
| Entry Point | Role | Scale / Scope |
| :--- | :--- | :--- |
| [`src/api.py`](src/api.py) | FastAPI ASGI application (`v19.0`) | **340 REST endpoints**, Pydantic request/response contracts, CORS middleware, `/api/health` diagnostics, OpenAPI Swagger UI at `/docs` |
| [`main.py`](main.py) | Unified CLI orchestrator | **211 subcommands** covering training, scoring, drift, benchmarking, governance, lifecycle, and fleet management |
| [`app.py`](app.py) | Legacy Streamlit dashboard | Standalone exploratory UI preserved on port `8501` |

### 2. Core & Configuration (`src/core/`)
- [`src/core/paths.py`](src/core/paths.py): Centralized path resolution (`PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `OUTPUTS_DIR`) with `get_registry_db_path()` supporting `DATASET_REGISTRY_DB_PATH` environment overrides for isolated testing and multi-environment deployment.
- [`src/core/schema.py`](src/core/schema.py): Canonical feature schemas (**28 v1 features**, **60 v2 features**), quality score bounds, and data contracts.

### 3. Application Services (`src/services/`)
42 specialized service modules coordinate validation, persistence, and cross-engine workflows:
- **Ingestion & Workspace**: `src/services/ingestion/` (pluggable parser factory for CSV, TSV, Excel, Parquet, JSON, JSONL), `dataset_service.py`, `dataset_workspace_service.py`, `dataset_version_service.py`, `dataset_download_service.py`, `workflow_orchestrator_service.py`.
- **Quality & Diagnostics**: `quality_service.py`, `dataset_doctor_service.py`, `what_if_service.py`, `drift_service.py`, `risk_service.py`, `recommendation_service.py`.
- **Discovery & Requirements**: `problem_intelligence_service.py`, `data_requirement_service.py`, `dataset_discovery_service.py`, `dataset_verification_service.py`, `dataset_matching_service.py`, `dataset_bundle_service.py`.
- **Algorithm & Model Evaluation**: `algorithm_registry_service.py`, `problem_dataset_algorithm_service.py`, `algorithm_decision_service.py`, `algorithm_evaluation_service.py`, `performance_monitoring_service.py`, `robustness_service.py`, `model_benchmark_service.py`, `calibration_service.py`, `selective_prediction_service.py`, `model_selection_service.py`, `model_decision_service.py`.
- **Enterprise Governance & Operations**: `model_lifecycle_service.py`, `model_change_service.py`, `model_validation_service.py`, `model_fleet_service.py`, `governance_service.py`, `model_risk_service.py`, `incident_service.py`, `operation_service.py`, `resilience_service.py`, `crisis_service.py`.

### 4. Domain ML & Intelligence Engines (`src/analyzers/` & `src/ml/`)
36 modular packages implement deterministic statistical checks, ML training/inference, and decision engines:

| Subsystem | Package(s) | Core Responsibilities |
| :--- | :--- | :--- |
| **Profiling & Quality** | `src/analyzers/`, `src/ml/` | Statistical profiling, 0–100 Random Forest Quality Score, Extra Trees / XGBoost comparisons |
| **Classification & XAI** | `classification/`, `explainability/` | Binary readiness, 5-tier multiclass, 10-label multilabel risk models, SHAP & fallback attributions |
| **Integrity & Drift** | `leakage/`, `drift/` | Target correlation (`|r| > 0.95`), duplicate/proxy scans; KS, PSI, Chi-Square, JS-divergence + BH-FDR |
| **Resilience & Reliability** | `monitoring/`, `robustness/`, `benchmarking/`, `calibration/`, `selective_prediction/` | Bootstrap CIs, 6 perturbation stress tests, K-Fold Pareto frontiers, ECE/MCE reliability, AURC abstention |
| **Problem & Discovery** | `problem_intelligence/`, `data_requirements/`, `dataset_discovery/`, `dataset_verification/`, `dataset_matching/`, `dataset_bundle/` | NL problem contracts, modality/sample constraints, HF/OpenML/Kaggle/UCI search, multi-table bundles |
| **Algorithm Intelligence** | `algorithm_registry/`, `problem_dataset_algorithm/`, `algorithm_decision/`, `algorithm_evaluation/`, `model_selection/`, `model_decision/` | Capability catalog, constraint matrix, suitability scoring, empirical trials, multi-objective selection |
| **MLOps & Safety** | `model_lifecycle/`, `model_change/`, `model_validation/`, `model_fleet/`, `governance/`, `model_risk/`, `risk/`, `model_incident/`, `model_operations/`, `model_resilience/`, `model_crisis/` | Lifecycle state machines, change contracts, fleet registries, compliance gates, fairness, incidents, crisis kill-switches |

---

## 🎨 Frontend SPA Architecture

The frontend (`frontend/src/`) is a **React 19 + Vite v8.2 + Tailwind CSS v4** Single Page Application with code-split lazy views and hash-synced navigation:

```mermaid
flowchart LR
    MAIN["main.jsx"] --> APP["App.jsx<br/>Hash State (#tab) • Error Boundaries • Global Dataset Context"]
    APP --> SHELL["Navigation Shell (components/navigation/)<br/>AppHeader • AppSidebar • CommandPalette • AllToolsView • navConfig.js"]
    APP --> DS["Design System<br/>design-system/tokens.js • components/ui/<br/>(Button, Badge, Panel, Input, Select, Modal, EmptyState, PageHeader)"]
    APP --> VIEWS["Lazy-Loaded Domain Views (React.Suspense)"]
    VIEWS --> V1["DatasetWorkspaceView & UnifiedWorkflowView"]
    VIEWS --> V2["ModelGovernanceView & RiskResponsibleAIView"]
    VIEWS --> V3["IncidentSafetyView & ModelOperationsView"]
    VIEWS --> V4["ResilienceRecoveryView & CrisisDecisionView & OperationsCommandCenter"]
```

- **Accessibility & UX**: ARIA landmarks, `scope="col"` table headers, `htmlFor` form bindings, keyboard-accessible `CommandPalette`, and explicit empty states when accessing dataset-dependent tools before ingestion.
- **Verification**: Validated via `node --test test_navigation.test.js` (16 architecture/accessibility tests) and `tests/test_frontend_architecture.py`.

---

## 🔄 Data Flow & Persistence Architecture

### End-to-End Ingestion, Assessment & Versioning Flow

```mermaid
sequenceDiagram
    actor Operator
    participant UI as React SPA
    participant API as FastAPI (src/api.py)
    participant Ingest as MultiFormatIngestionEngine
    participant Analyzer as DatasetAnalyzer & QualityModel
    participant Registry as DatasetVersionRegistry (SQLite)

    Operator->>UI: Upload file (CSV/TSV/XLSX/Parquet/JSON/JSONL <= 100 MB)
    UI->>API: POST /api/ingest/assess
    API->>Ingest: Parse & validate schema
    Ingest-->>API: DataFrame + bounded 50-row preview (target = None)
    API->>Analyzer: Profile columns + predict 0-100 quality score
    Analyzer-->>API: Health dimensions + remediation actions
    API-->>UI: Assessment payload (explicitly separates facts vs predictions)

    Operator->>UI: Manually select target column & click Register
    UI->>API: POST /api/datasets/register
    API->>Registry: Compute order-invariant SHA-256 + schema hash
    Registry-->>API: Idempotent sequential ID (e.g. DS-0001)
    API-->>UI: Version record & lineage metadata
```

### Persistence Topology
- **SQLite Metadata Registries** (auto-created on first run, excluded from Git via `*.db`):
  - `data/registry.db` — Core 56-table metadata registry (versions, drift, performance, robustness, benchmarks, calibration, selective prediction, problems, requirements, discovery, verification, matching, bundles).
  - Domain databases: `model_lifecycle.db`, `data/pda.db`, `data/algorithm_decision.db`, `data/algorithm_experiments.db`, `data/model_decisions.db`, `data/model_selection.db`.
- **Runtime JSON Stores** (excluded from Git): `data/experiments/`, `data/governance/`, `data/model_change/`, `data/validations/`, `data/risk_registries/`, `outputs/model_fleets/`.
- **Tracked Static Assets**:
  - Pre-trained models (`models/*.pkl`) & evaluation plots (`models/*.png`).
  - Synthetic benchmark datasets (`data/synthetic_dataset.csv`, `data/synthetic_binary_dataset.csv`, `data/synthetic_multiclass_dataset.csv`, `data/synthetic_multilabel_dataset.csv`).
  - Champion model metric summaries (`outputs/*.csv`).

---

## 🚀 Platform Capabilities (6 Groups / 33 Tools)

Defined canonically in [`frontend/src/components/navigation/navConfig.js`](frontend/src/components/navigation/navConfig.js):

| # | Navigation Group | Registered Tools |
| :-: | :--- | :--- |
| **1** | **Overview & Data Workspace** (4) | Dataset Workspace, Readiness Dashboard, Detailed Analytics, Version History |
| **2** | **Data Discovery & Monitoring** (4) | Dataset Discovery, Data Requirements, Leakage Guardian, Drift Monitor |
| **3** | **Problem & Algorithm Intelligence** (7) | Problem Intelligence, Algorithm Registry, PDA Intelligence, Decision Intelligence, Decision Intelligence Hub, Experiment Intelligence, ML Experiment Lab |
| **4** | **Model Evaluation & Reliability** (11) | Binary ML Readiness, 5-Tier Multiclass, Multilabel Risks, Explainable AI (XAI), AI Dataset Doctor, What-If Lab, Model Performance, Model Robustness, Model Benchmarks, Model Calibration, Selective Prediction |
| **5** | **Governance, Risk & Safety** (3) | Model Governance, Risk & Responsible AI, Incident & Safety |
| **6** | **Resilience, Crisis & Operations** (4) | Model Operations, Resilience & Recovery, Crisis & Decision, Crisis Operations Center |

---

## 🌐 Dataset Discovery Provider Boundaries

| Provider | Automated Download | Bounded Preview | Direct Import | Operational Boundaries & Handling |
| :--- | :---: | :---: | :---: | :--- |
| **Hugging Face Hub** | ✅ Supported | ✅ 50 rows | ✅ Supported | Supports single-file tabular repositories (`.csv`, `.parquet`). Multi-part splits or custom loading scripts fail closed with a direct source link. |
| **OpenML** | ✅ Supported | ✅ 50 rows | ✅ Supported | Direct automated CSV downloads via OpenML public endpoints. |
| **Kaggle** | ⚠️ External | ⚠️ External | ⚠️ External | Requires user authentication and license acceptance; automated download is disabled by design with a direct **"Open Source Only (Auth Required)"** link. |
| **UCI Repository** | ⚠️ External | ⚠️ External | ⚠️ External | Multi-file compressed archives without standardized single-file REST endpoints; directs operators to canonical source URLs. |
| **Offline Fixtures** | ✅ Supported | ✅ 50 rows | ✅ Supported | When `DISCOVERY_OFFLINE_MODE=1` or offline, local fixtures are served and tagged with an amber **"Demo / Offline Fixture"** badge. |

---

## 📁 Project Repository Structure

```text
Dataset Quality Score Predictor/
├── .env.example                 # Environment configuration template (zero secrets)
├── .gitattributes               # Cross-platform LF/CRLF & binary artifact rules
├── .gitignore                   # Excludes venvs, node_modules, *.db, runtime JSONs, caches
├── pyproject.toml               # Python project metadata & pytest configuration
├── requirements.txt             # Pinned Python 3.11+ dependencies (UTF-8)
├── README.md                    # System & project architecture handbook
├── CHANGELOG.md                 # Factual release notes (v1.0.0-RC)
├── PRODUCT_ROADMAP.md           # Evolution roadmap & milestone ledger
├── main.py                      # Unified CLI manager (211 subcommands)
├── app.py                       # Preserved Streamlit standalone dashboard
├── src/
│   ├── api.py                   # FastAPI ASGI server (340 endpoints)
│   ├── analyzers/               # Statistical & structural dataset profiler
│   ├── core/                    # Paths (paths.py) & feature schemas (schema.py)
│   ├── services/                # 42 domain services + multi-format ingestion parsers
│   └── ml/                      # 36 ML, XAI, drift, resilience, discovery & MLOps packages
├── frontend/
│   ├── package.json             # React 19, Vite 8, Tailwind CSS v4, Recharts, oxlint
│   ├── test_navigation.test.js  # Frontend navigation & accessibility tests (16 tests)
│   └── src/
│       ├── App.jsx              # Root SPA router, state management & tool rendering
│       ├── design-system/       # Centralized design tokens
│       └── components/          # UI primitives, navigation shell & lazy domain views
├── models/                      # Pre-trained Joblib models (.pkl) & evaluation plots (.png)
├── data/
│   └── synthetic_*.csv          # Static benchmark & demonstration datasets
├── outputs/                     # Champion model comparison & feature importance CSVs
├── scripts/                     # Database audit & legacy record reconciliation utilities
├── tests/                       # 50 pytest modules with isolated temp DB fixtures
├── notebooks/                   # Exploratory notebooks workspace
└── docs/
    ├── INSTALLATION.md          # Setup, virtualenv & troubleshooting guide
    ├── USER_GUIDE.md            # Operator handbook across all 33 tools
    ├── DEMO_GUIDE.md            # Repeatable 8-step live demonstration script
    ├── PHASE_*.md               # Phase 11.5–29 technical specifications & audits
    └── reports/                 # Phase G0–H release readiness & audit reports
```

---

## 💻 Quickstart Installation & Execution

For detailed instructions and troubleshooting, see [`docs/INSTALLATION.md`](docs/INSTALLATION.md).

> [!NOTE]
> **Verification Scope**: Startup commands and manifests are verified against the active development runtime. Automated clean-machine installation on an isolated host was not executed in `v1.0-RC`.

### Prerequisites
- **Python**: `3.11 – 3.14` (64-bit)
- **Node.js & npm**: `Node.js 18+` and `npm 9+`

### 1. Backend Setup (FastAPI)
```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```
- **Health Check**: `http://127.0.0.1:8000/api/health`
- **API Docs (Swagger)**: `http://127.0.0.1:8000/docs`

### 2. Frontend Setup (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
- **Web App**: `http://127.0.0.1:5173`

### 3. Alternative Entry Points
```bash
# Unified CLI
python main.py --help

# Standalone Streamlit Dashboard
streamlit run app.py --server.port 8501
```

---

## 🧪 Testing & Verification

### Backend Python Suite (`pytest`)
[`tests/conftest.py`](tests/conftest.py) isolates test runs from production databases using `DATASET_REGISTRY_DB_PATH` in temporary directories.
```bash
# Targeted core, CLI, API & frontend architecture tests
pytest tests/test_data_requirements.py tests/test_drift.py tests/test_dataset_versioning.py tests/test_api.py tests/test_frontend_architecture.py tests/test_dataset_registry_isolation.py -v

# Discovery, download & workspace workflows
pytest tests/test_dataset_download.py tests/test_dataset_discovery_e2e.py tests/test_dataset_workspace.py -v

# Resilience, calibration & selective prediction
pytest tests/test_robustness.py tests/test_model_calibration.py tests/test_selective_prediction.py -v
```
*(Full 4,464-test baseline verified in Phase G1C; 112 targeted portable CLI/API/architecture tests verified after Git-readiness updates).*

### Frontend Suite (`frontend/`)
```bash
cd frontend
npm test        # 16/16 navigation & accessibility tests
npm run lint    # oxlint static analysis (0 errors)
npm run build   # Vite production bundle
```

---

## ⚠️ Known Limitations & Boundaries

1. **Kaggle & UCI Automated Downloads**: Intentionally disabled due to authentication/license agreements (Kaggle) and multi-file archive packaging (UCI). Canonical source links are provided.
2. **Hugging Face Complex Repositories**: Multi-split directory structures or Python loading scripts fail closed safely and require manual download.
3. **SQLite Concurrency**: Local persistence uses SQLite (with WAL mode where configured). Multi-worker distributed deployments should swap in a client-server SQL backend.
4. **Explicit Target Selection**: Target columns are never auto-assigned; supervised evaluation workflows remain gated until the operator selects a target column.

---

## 📜 Documentation Index

- [`docs/INSTALLATION.md`](docs/INSTALLATION.md) — Environment setup, dependency pinning, and troubleshooting.
- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) — Complete operator guide covering ingestion, 33 tools, and governance.
- [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) — Repeatable 8-step demonstration using `data/synthetic_dataset.csv`.
- [`CHANGELOG.md`](CHANGELOG.md) — Release history and verified capabilities.
- [`PRODUCT_ROADMAP.md`](PRODUCT_ROADMAP.md) — Evolution milestones (`P0`–`P7`).
- [`.env.example`](.env.example) — Documented environment variables with safe defaults.

---

## ⚖️ License & Contribution

- **License Status**: No license has currently been selected for this project. All rights and distribution terms remain unassigned until formal selection by the project owner.
- **Contributions**: Pull requests and issues should preserve existing scientific governance invariants, pass `pytest` and `frontend` checks, and avoid committing runtime databases, secrets, or local machine paths.

---

<div align="center">

**DataInsight AI (`v1.0-RC`)** — Built for rigorous dataset readiness, empirical model resilience, and auditable ML governance.

[⬆ Back to Top](#datainsight-ai)

</div>

