# DataInsight AI — Demonstration Guide & Script

This document provides a concise, step-by-step walkthrough for demonstrating **DataInsight AI (v1.0-RC)** to technical stakeholders, data teams, and reviewers.

The demonstration uses only built-in synthetic benchmark fixtures or sample datasets. It does not use private data, does not expose credentials, and strictly identifies offline fixtures.

---

## Demonstration Overview

- **Estimated Duration**: 10 – 15 minutes
- **Target Audience**: Data Scientists, ML Engineers, MLOps Practitioners, and Technical Evaluators
- **Prerequisites**: Backend API running on port `8000`, Frontend running on port `5173`.
- **Sample File Used**: `data/synthetic_dataset.csv` or `temp_dataset.csv` (included in repository)

---

## 8-Step Repeatable Demo Sequence

```text
1. Open App ─► 2. Upload Data ─► 3. Inspect Quality ─► 4. Select Target
                                                              │
8. Show Caveats ◄─ 7. Run ML Tools ◄─ 6. Data Finder ◄─ 5. Register Version
```

---

### Step 1: Open DataInsight AI

1. Launch your browser and navigate to:
   ```text
   http://127.0.0.1:5173
   ```
2. **Talking Point**:
   > *"DataInsight AI is an enterprise dataset readiness and intelligence platform. It bridges the gap between raw data collection and production ML training by providing automated health profiling, drift monitoring, stress benchmarking, and dataset discovery."*
3. Point out the top header showing the active dataset status, active version identifier, and the sidebar with **6 canonical navigation groups** housing 33 specialized tools.

---

### Step 2: Upload a Supported Dataset

1. In the sidebar or top navigation, click **Upload & Ingestion** (or navigate to `http://127.0.0.1:5173/#upload`).
2. Demonstrate multi-format capability: mention support for `.csv`, `.tsv`, `.xlsx`, `.parquet`, `.json`, and `.jsonl` up to a **100 MB** upload quota.
3. Drag and drop `data/synthetic_dataset.csv` (or select `Browse Files` and choose `data/synthetic_dataset.csv`).
4. **Talking Point**:
   > *"Upon upload, the MultiFormatIngestionEngine parses the schema, validates structure, and renders a bounded 50-row preview table. Bounding the preview ensures instant UI responsiveness even with multi-megabyte files."*

---

### Step 3: Inspect Preview & Quality Findings

1. Navigate to **Dataset Doctor → Quality Predictor** (or click the Quality Score card on the workspace).
2. Show the **Dataset Quality Score (0–100)** computed by the trained Random Forest Regressor.
3. Review the 8 health dimensions:
   - Missing Values percentage
   - Duplicate Rows percentage
   - Outlier percentage
   - Feature Correlation and Multicollinearity
   - Class Imbalance ratio
   - Sample and Feature dimensionality counts
4. Point out the **Prioritized Actionable Cleaning Recommendations** (e.g. Imputation strategy, SMOTE or class re-weighting, correlation thresholding).
5. **Talking Point**:
   > *"Unlike basic summary statistics, DataInsight AI predicts non-linear readiness scores and provides prioritized, actionable remediation steps for data engineers before model training."*

---

### Step 4: Explicit Target Column Selection

1. Return to the **Dataset Workspace** overview.
2. Direct attention to the **Target Column** selector in the header.
3. Emphasize that the platform **never guesses or auto-assigns** target columns:
   - Select `quality_score` (or relevant label column).
4. Demonstrate how downstream modules react dynamically:
   - When no target is selected: tools operate in unsupervised or exploratory mode.
   - When a target is selected: supervised tools (Leakage Guardian, Class Imbalance, Task Detectors) activate.

---

### Step 5: Explicit Dataset Registration & Versioning

1. Click **Register in Registry** in the Dataset Workspace.
2. Enter descriptive metadata:
   - Tags: `demo,baseline`
   - Notes: `Baseline evaluation dataset for release demo`
3. Click **Submit Registration**.
4. Show the assigned sequential version ID (e.g., `DS-0001` or next available sequential identifier).
5. Navigate to **Overview & Ingestion → Dataset Registry** (`#registry`).
6. **Talking Point**:
   > *"DataInsight AI computes an order-invariant SHA-256 fingerprint of the data. Registration is strictly idempotent: re-registering the same content resolves to the existing version without bloating the registry. Metadata is tracked in SQLite while raw data files remain external."*
7. Demonstrate the **Semantic Diff** tab: select two versions to compare row count deltas, schema additions/deletions, and quality score changes.

---

### Step 6: Explore Dataset Discovery & Provider Boundaries

1. Navigate to **Discovery & Matching → Data Finder** (`#discovery`).
2. In the search box, enter a search term: e.g., `churn` or `housing`.
3. Filter by provider:
   - **Hugging Face Hub**: Click on a candidate card to view the **Details Modal**. Explain that for single-file tabular repositories (`.csv`, `.parquet`), the platform provides automated in-app download, 50-row preview, and direct workspace import.
   - **OpenML**: Demonstrate OpenML candidates with direct CSV download support.
   - **Kaggle**: Select Kaggle filter. Show that Kaggle candidates display an explicit **"Open Source Only (Auth Required)"** badge and provide direct links to the canonical Kaggle URL.
   - **UCI Machine Learning**: Show the **"Open Source Only (Archive Packaging)"** badge, explaining that UCI distributes multi-file compressed archives requiring external navigation.
4. **Offline Fixture Demonstration**:
   - If running in offline mode (`DISCOVERY_OFFLINE_MODE=1`) or with local fixtures, show the amber **"Demo / Offline Fixture"** tag.
   - **Talking Point**:
   > *"DataInsight AI maintains complete transparency: we never pretend offline fixtures are live internet downloads, and we respect provider licensing boundaries by directing users to authentication-protected sources when automated download is unavailable."*

---

### Step 7: Demonstrate Implemented ML Evaluation & Resilience Tools

1. Navigate to **Model Resilience → Stress Benchmark** (`#robustness`).
2. Show the **6 Controlled Stress Scenarios**:
   - Missingness Shift (0% to 50%)
   - Outlier Shift ($\pm 4.0\sigma$)
   - Distribution Shift ($0.0\sigma$ to $1.0\sigma$)
   - Category Shift (Out-of-vocabulary injection)
   - Gaussian Noise
   - Class Imbalance Stress
3. Highlight that model weights are fixed on reference data and evaluated against perturbations without retraining or leakage.
4. Navigate to **Model Resilience → Model Calibration** (`#calibration`):
   - Show the 10-bin **Reliability Diagram** comparing mean predicted probability against observed outcome frequency.
   - Show Brier Score and Expected Calibration Error (ECE).
5. Navigate to **Model Resilience → Selective Prediction** (`#selective`):
   - Show the **Risk-Coverage Curve** and AURC metrics.
   - Review the **Human Review Queue** highlighting high-confidence errors flagged for inspection.

---

### Step 8: Results, Evidence & Non-Causal Communication

1. Review the summary outputs in the **Lineage Graph** and **Experiment Lab**.
2. **Talking Point**:
   > *"A core principle of DataInsight AI is scientific integrity:
   > - Distribution drift is not conflated with causal model failure.
   > - Empirical CV results are reported with 95% bootstrap confidence intervals.
   > - Predictions, empirical results, recommendations, and verified facts are distinctly labeled across all interfaces."*
3. Conclude by answering audience questions and pointing to `docs/USER_GUIDE.md` and `docs/INSTALLATION.md`.

---

## Demonstration Recovery & Reset

If you need to reset the active workspace between demonstration sessions:
1. In the header bar, click the **Reset Workspace** or upload a fresh file.
2. The SQLite registry (`data/registry.db`) remains persistent and intact.
