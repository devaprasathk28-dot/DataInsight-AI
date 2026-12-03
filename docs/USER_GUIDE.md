# DataInsight AI — User Guide & Operator Handbook

This guide details the workflows, operational paradigms, and best practices for using **DataInsight AI (v1.0-RC)** — an enterprise-grade dataset readiness, health profiling, model resilience, and discovery platform.

---

## 1. Governing Scientific Principles

DataInsight AI adheres to strict data governance and statistical rigor standards:

1. **Explicit Distinctions Across Information Types**:
   - **Predictions**: Model-generated outputs (e.g., Random Forest Dataset Quality Score, Task Predictions) representing estimated values based on training data.
   - **Empirical Results**: Directly observed benchmark measurements from controlled evaluation runs (e.g., K-fold CV accuracy, Brier scores, stress degradation curves).
   - **Recommendations**: Prioritized, rule-based or heuristic suggestions for data cleaning, transformation, or pipeline selection.
   - **Verified Facts**: Ground-truth dataset properties calculated deterministically (e.g., exact row counts, missing null counts, duplicate records, SHA-256 content hashes).
2. **Strict Non-Causal Grounding**:
   - Observational distribution shift $\neq$ causal model degradation.
   - Benchmark rankings indicate observed comparative performance under specific protocols; they are never described as absolute proofs of universal algorithmic superiority.
3. **Explicit User Agency**:
   - Zero automatic mutation of datasets or registries.
   - Target columns are never auto-assigned or guessed silently; operators must explicitly select target features.
   - Remote datasets are downloaded to isolated staging areas and only imported into active workspaces via explicit user action.

---

## 2. Platform Navigation Architecture

The DataInsight AI interface organizes 33 specialized tools across 6 canonical navigation groups:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DataInsight AI v1.0-RC                            │
├─────────────────────┬───────────────────────────────────────────────────────┤
│ Group               │ Implemented Tools & Modules                           │
├─────────────────────┼───────────────────────────────────────────────────────┤
│ 1. Overview &       │ • Dataset Workspace (Active dataset inspection)       │
│    Ingestion        │ • Upload & Ingestion (Multi-format intake)            │
│                     │ • Dataset Registry (Version history & semantic diff)  │
├─────────────────────┼───────────────────────────────────────────────────────┤
│ 2. Dataset Doctor   │ • Data Profiler (Statistical summary & distributions) │
│                     │ • Quality Predictor (RF-based 0-100 score)            │
│                     │ • Data Leakage Guardian (Target & train/test leakage) │
│                     │ • Dataset Drift Detector (KS, PSI, Chi-Sq, FDR)       │
│                     │ • What-If Simulator (Controlled perturbation preview) │
├─────────────────────┼───────────────────────────────────────────────────────┤
│ 3. Model Resilience │ • Performance Monitor (OOD empirical evaluation)      │
│                     │ • Stress Benchmark (6 controlled stress scenarios)    │
│                     │ • Model Benchmarking (Multi-model cross-validation)   │
│                     │ • Model Calibration (ECE, MCE, reliability diagrams)  │
│                     │ • Selective Prediction (Risk-coverage & abstention)   │
├─────────────────────┼───────────────────────────────────────────────────────┤
│ 4. Discovery &      │ • Problem Intelligence (NL problem formulation)       │
│    Matching         │ • Requirement Intelligence (Data specs & constraints) │
│                     │ • Data Finder (Multi-provider search & import)        │
│                     │ • Dataset Verification (Integrity & schema validation)│
│                     │ • Dataset Matching (Semantic fit to problem specs)    │
│                     │ • Dataset Bundle (Multi-table composite readiness)    │
├─────────────────────┼───────────────────────────────────────────────────────┤
│ 5. Decision         │ • Algorithm Registry (Capability taxonomy)            │
│    Intelligence     │ • Suitability Decision (Rule-based algorithm triage)  │
│                     │ • Empirical Evaluation (Automated benchmark runs)     │
│                     │ • Model Decision Intelligence (Multi-objective Pareto)│
│                     │ • Change Governance (Model lifecycle & risk control)  │
├─────────────────────┼───────────────────────────────────────────────────────┤
│ 6. Registry & Audit │ • Lineage Graph (End-to-end provenance DAG)           │
│                     │ • Experiment Lab (Tracked training runs)              │
│                     │ • Metric Store (Longitudinal metric tracking)         │
│                     │ • Audit Log (Immutable operator action ledger)        │
│                     │ • System Health (Platform diagnostics & connectivity) │
└─────────────────────┴───────────────────────────────────────────────────────┘
```

---

## 3. Ingestion & Dataset Workspace Workflow

### 3.1 Supported Dataset Formats & Limits
DataInsight AI features the `MultiFormatIngestionEngine` supporting:
- **Comma-Separated Values** (`.csv`)
- **Tab-Separated Values** (`.tsv`)
- **Microsoft Excel Workbooks** (`.xlsx`, `.xls`)
- **Apache Parquet** (`.parquet`)
- **JSON Arrays** (`.json`)
- **Newline-Delimited JSON** (`.jsonl`)

**Upload & Preview Limits:**
- **Maximum File Size Quota**: 100 MB per file.
- **Bounded Interactive Preview**: Maximum 50 rows displayed in the browser table to preserve high UI responsiveness on large files.

### 3.2 Upload & Preview Steps
1. Navigate to **Overview & Ingestion → Upload & Ingestion** (or press `Upload` in the top header).
2. Drag and drop your file into the dashed dropzone, or click **Browse Files**.
3. The platform validates file format, parses the schema, calculates row and column counts, and displays a bounded 50-row preview table.
4. Review column names, inferred data types, and initial missing value counts.

### 3.3 Explicit Target Column Selection
Target features are **never guessed or auto-assigned**. If your workflow involves supervised learning:
1. Locate the **Target Column** dropdown selector in the Dataset Workspace header.
2. Select your designated label/target column (e.g. `churn`, `target`, `price`).
3. To clear the target assignment, select `-- None (Unsupervised / Raw Profiling) --`.
4. Downstream modules (e.g. Class Imbalance, Leakage Guardian, Model Benchmarking) automatically adapt based on whether a target is assigned.

### 3.4 Explicit Dataset Registration & Versioning
Uploading a dataset to the active workspace does **not** silently write to the registry. To record a version:
1. In the Dataset Workspace, click **Register in Registry**.
2. Provide optional semantic tags (e.g., `baseline`, `q3_eval`) and descriptive notes.
3. The platform computes a content-addressable **SHA-256 fingerprint** (invariant to column order, sensitive to cell values).
4. If identical data was previously registered, the platform resolves to the existing identifier (idempotent).
5. If new, the platform assigns a sequential identifier (e.g. `DS-0001`, `DS-0002`) and records metadata in `data/registry.db`.

---

## 4. Dataset Discovery & Data Finder Workflow

The **Data Finder** module allows operators to search, inspect, download, preview, and import public machine learning datasets from top open-source repositories.

```text
Discovery Search ─► Candidate Inspection Modal ─► Isolated Download ─► 50-Row Preview ─► Explicit Workspace Import
```

### 4.1 Search & Filtering
1. Navigate to **Discovery & Matching → Data Finder**.
2. Enter search keywords (e.g. `customer churn`, `housing prices`, `cardiovascular`).
3. Filter by repository provider:
   - **All Providers**: Aggregated federated query.
   - **Hugging Face Hub**: NLP, tabular, and multimodal repositories.
   - **OpenML**: Standardized machine learning benchmark datasets.
   - **Kaggle**: Competitive and community datasets.
   - **UCI Machine Learning Repository**: Canonical academic datasets.
4. Filter by Task Type (Classification, Regression, Clustering) or License (MIT, Apache-2.0, CC-BY-4.0).

### 4.2 Candidate Inspection
Click on any candidate card to open the **Candidate Details Modal**:
- **Dataset Title & Canonical ID**
- **Description & Creator/Maintainer**
- **License Type & Modality**
- **Features List & Approximate Row Count**
- **Provenance Link & Original Source URL**
- **Action Availability Status**

### 4.3 Provider Capabilities & Operational Boundaries

| Provider | In-App Download | Preview Support | Direct Import | Operational Behavior & Boundaries |
| :--- | :---: | :---: | :---: | :--- |
| **Hugging Face Hub** | Yes | Yes (50 rows) | Yes | Automated download succeeds for repositories with standard tabular single-file structures (`.csv`, `.parquet`). Repositories with custom loading scripts or complex multi-split shards fail closed safely and direct users to the open-source web page. |
| **OpenML** | Yes | Yes (50 rows) | Yes | Automated direct CSV retrieval via OpenML public download endpoints. |
| **Kaggle** | External | External | External | Kaggle requires user account authentication and per-dataset license agreement acceptance. In-app download is disabled by design. The interface provides a verified direct **"Open Source"** link. |
| **UCI Machine Learning** | External | External | External | UCI datasets are distributed as compressed archives (`.zip`, `.tar.gz`) without standardized single-file REST endpoints. In-app automated download is disabled; direct link to the canonical repository page is provided. |
| **Offline Fixtures** | Yes | Yes | Yes | When working offline or in CI environments (`DISCOVERY_OFFLINE_MODE=1`), verified local sample fixtures are used, clearly marked with an amber **"Demo / Offline Fixture"** badge. |

### 4.4 Staging, Preview & Import Workflow
1. Click **Download** on a supported candidate (e.g. Hugging Face or OpenML).
2. The dataset is retrieved into an isolated local staging directory (`data/download_stages/`) without altering active data.
3. The modal displays a live **50-Row Bounded Preview** table showing actual downloaded records, columns, and types.
4. To load the staged dataset into your active session, click **Import to Workspace**.
5. The dataset is ingested into the Dataset Workspace with full provenance metadata recorded:
   - `source_provider`: e.g. `HuggingFace`, `OpenML`
   - `provider_dataset_id`: Original repository ID
   - `download_timestamp`: UTC timestamp of retrieval
   - `target_column`: Cleared by default, ready for operator selection.

---

## 5. Dataset Doctor & Health Diagnostics

### 5.1 Dataset Quality Score Predictor
- Calculates an empirical **0–100 Dataset Quality Score** using a trained Random Forest Regressor.
- Evaluates 8 core dimensions: Missing Values, Duplicate Rows, Outliers, Class Imbalance, Feature Correlation, Sample Count, Feature Count, and Average Variance.
- Outputs tier classifications (`Poor`, `Average`, `Good`, `Excellent`) and prioritized actionable recommendations.

### 5.2 Data Leakage Guardian
- Analyzes candidate features for target leakage and train/test contamination:
  - Exact duplicates and near-duplicate records.
  - Suspiciously high correlations with target columns ($|r| > 0.95$).
  - Information leakage via proxy identifier columns.

### 5.3 Dataset Drift & Continuous Monitoring
- Evaluates statistical distribution shifts between a Reference version and a Current version:
  - **Numerical**: 2-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).
  - **Categorical**: Chi-Square test of independence and Jensen-Shannon divergence.
  - **Multiple Testing Control**: Benjamini-Hochberg False Discovery Rate (FDR) adjustment across all feature p-values.
  - **Small-Sample Guard**: Any feature with $N < 30$ observations yields `INSUFFICIENT_DATA`.

---

## 6. Model Resilience & Decision Intelligence

### 6.1 Controlled Stress Benchmarking
Evaluates how trained models degrade when evaluation data is exposed to controlled perturbations without retraining:
- **Missingness Shift**: Random MCAR masking (0% to 50%).
- **Outlier Shift**: Additive extreme numeric perturbations ($\pm 4.0\sigma$).
- **Distribution Shift**: Additive mean shift ($0.0\sigma$ to $1.0\sigma$).
- **Category Shift**: Out-of-vocabulary category injection (0% to 30%).
- **Gaussian Noise**: Additive zero-mean Gaussian noise.
- **Class Imbalance Stress**: Minority subsampling (down to 10% retention).

### 6.2 Model Calibration & Selective Prediction
- **Calibration**: Brier score, Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and 10-bin reliability diagrams.
- **Selective Prediction**: Risk-coverage curves and Area Under Risk-Coverage Curve (AURC). Configures rejection thresholds $\tau$ and flags high-confidence errors into an immutable human review queue.

---

## 7. Operational Safety & Data Protection Summary

- **Single-Node Metadata**: SQLite database (`data/registry.db`) is metadata-only; raw dataset bytes are never duplicated into database tables.
- **Clean Database Initialization**: Fresh installations dynamically create the SQLite metadata schema on first startup, avoiding pre-bundled binary databases with machine-specific paths.
- **Privacy Protection**: No raw feature vectors or sensitive personal data are stored in human review queues or audit logs.
- **Idempotent Ingestion**: Re-uploading identical datasets does not create redundant versions.
