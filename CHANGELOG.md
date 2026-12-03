# Changelog — DataInsight AI

All notable changes to the **DataInsight AI** platform are documented in this file.
This changelog strictly reflects verified implementations from codebase phases and commits. No historical entries are fabricated.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [1.0.0-RC] - 2026-10-17

### Added
- **Documentation & Packaging (Phase H)**:
  - Added comprehensive `docs/INSTALLATION.md` with step-by-step instructions for Python venv, Node/npm, configuration parameters, and common troubleshooting solutions.
  - Added in-depth `docs/USER_GUIDE.md` covering ingestion, 50-row bounded previews, manual target column selection, 33 tools across 6 groups, and scientific governance principles.
  - Added repeatable `docs/DEMO_GUIDE.md` detailing an 8-step live demonstration sequence using synthetic fixtures without leaking private data or secrets.
  - Added root `.env.example` with verified environment variables and safe default configurations.
  - Added root `.gitignore` covering Python venvs, `.pytest_cache`, Node modules, dist folders, logs, local caches, and temporary staging areas while preserving `data/registry.db`.
  - Upgraded `requirements.txt` to UTF-8 encoding with fully pinned versions matching the verified runtime environment (FastAPI, Uvicorn, Pandas, Scikit-learn, XGBoost, OpenPyXL, PyArrow, etc.).
- **Data Finder Download, Preview & Import Engine (Phase G2.1 – G2.2)**:
  - Implemented automated download engine (`DatasetDownloadEngine`) supporting direct single-file tabular downloads from Hugging Face Hub (`.csv`, `.parquet`) and OpenML (`.csv`).
  - Added isolated local staging directory (`data/download_stages/`) preventing unverified network files from polluting active user workspaces.
  - Added bounded 50-row preview for downloaded candidates inside the details modal prior to workspace import.
  - Added explicit "Import to Workspace" action button with full provenance tracking (`source_provider`, `provider_dataset_id`, `download_timestamp`).
  - Added amber "Demo / Offline Fixture" badge when running offline or using local fallback fixtures.
  - Fails closed safely for authentication-protected providers (Kaggle) and archive-packaged repositories (UCI), directing users to verified external open-source URLs.
- **Frontend Enterprise Design System (Phase F, G0 – G1B)**:
  - Built React 19 + Vite + Tailwind CSS v4 frontend housing 33 tools across 6 canonical navigation groups:
    1. Overview & Ingestion (Workspace, Upload, Registry)
    2. Dataset Doctor (Profiler, Quality Score, Leakage Guardian, Drift Detector, What-If Simulator)
    3. Model Resilience (Performance Monitor, Stress Benchmark, Model Benchmarking, Calibration, Selective Prediction)
    4. Discovery & Matching (Problem Intelligence, Requirement Intelligence, Data Finder, Verification, Matching, Bundle)
    5. Decision Intelligence (Algorithm Registry, Suitability Decision, Empirical Evaluation, Model Decision, Change Governance)
    6. Registry & Audit (Lineage Graph, Experiment Lab, Metric Store, Audit Log, System Health)
  - Full ARIA accessibility, keyboard navigability, high-contrast badges, and React Error Boundaries across all modules.
  - Streamlit dashboard (`app.py`) preserved for standalone exploratory workflows.
- **Core Intelligence & Machine Learning Engines (Phases 11 – 29)**:
  - Non-linear Random Forest Dataset Quality Score (0–100) across 8 dataset health dimensions.
  - Content-addressable SHA-256 dataset versioning with sequential IDs (`DS-XXXX`) and idempotent SQLite metadata storage (`data/registry.db`).
  - Multi-vector statistical drift detection (2-sample KS, PSI, Chi-Square, JS-divergence) with Benjamini-Hochberg FDR correction and small-sample guards ($N < 30$).
  - Out-of-distribution empirical model performance monitoring with paired bootstrap 95% confidence intervals.
  - Controlled model stress benchmarking across 6 perturbation scenarios (missingness, outliers, distribution shift, novel categories, Gaussian noise, class imbalance) with direction-aware degradation.
  - Multi-model leakage-free cross-validation, fold-paired difference testing, and Pareto trade-off frontiers.
  - Model calibration diagnostics: Brier score, log loss, ECE, MCE, and 10-bin reliability diagrams.
  - Selective prediction risk-coverage analysis, AURC calculation, and immutable human review queue.
  - Natural-language ML problem formulation into machine-readable `ProblemSpecification` contracts.

### Changed
- Converted `requirements.txt` from UTF-16LE to standard UTF-8 (without BOM) and included previously omitted runtime dependencies (`fastapi`, `pydantic`, `openpyxl`, `xgboost`, `pytest`).
- Target column selection is strictly manual: datasets loaded into the workspace default to unassigned target columns to prevent accidental supervised assumptions.
- Ingestion preview bounded to 50 rows for all formats to ensure instant rendering and memory efficiency.
- Reconciled all frontend routes and API endpoints to strictly match backend contracts.

### Fixed
- Fixed Hugging Face candidate download handling to gracefully detect multi-file directory structures and display clear status messages directing users to open the source URL.
- Fixed table header contrast and ARIA labels across Candidate Details modals and Workspace tables.
- Stabilized full Python test suite (4,464 passed tests in Phase G1C baseline; 436 targeted regression tests in Phase G2/G3).
- Fixed modal backdrop click-outside behavior ensuring preview state is properly reset when dismissing discovery dialogs.
- **Phase H.1 Release Corrections**:
  - Removed unsupported "Proprietary / All Rights Reserved" assertions; clarified that no license has currently been selected for this project.
  - Sanitized release packaging rules by excluding local SQLite runtime databases (`*.db`, `data/*.db`) in `.gitignore` to prevent distributing local development state or machine paths.
  - Documented clean first-run database auto-initialization (56 tables generated dynamically upon startup).
  - Clarified that clean installation on a fresh isolated machine remains unverified while manifests and active runtime were validated.

### Known Limitations
- **Kaggle In-App Automated Download**: Kaggle datasets require user account credentials and per-dataset license acceptance via Kaggle's web interface. In-app automated download is disabled; the interface provides direct "Open Source Only (Auth Required)" links.
- **UCI Machine Learning Repository**: Datasets on UCI are distributed as compressed archives (`.zip`, `.tar.gz`) without standardized single-file REST endpoints. In-app automated download is disabled; direct links to canonical archive pages are provided.
- **Hugging Face Multi-File / Non-Standard Repositories**: Automated download succeeds for standard single-file tabular datasets (`.csv`, `.parquet`). Repositories requiring Python loading scripts (`load_dataset()`) or multi-split directories fail closed safely and require manual export.
- **SQLite Concurrency**: The metadata registry (`data/registry.db`) is an SQLite database optimized for single-node installations. While WAL mode is supported, high-concurrency multi-worker deployments should configure a distributed database backend in future releases.
- **License Status**: No license has currently been selected for this project. All rights and distribution terms remain unassigned until formal selection by the project owner.
