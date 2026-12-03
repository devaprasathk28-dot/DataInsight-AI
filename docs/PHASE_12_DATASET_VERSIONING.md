# Phase 12 Specification: Dataset Versioning & Reproducibility Engine

**Project**: DataInsight AI  
**Status**: Implemented & Verified  
**Date**: September 2026  
**Canonical Schema Compliance**: V1 (28 features) & V2 (60 features)  
**Database**: SQLite (`data/registry.db`)  

---

## 1. Executive Summary & Objective

In modern machine learning platforms, dataset drift, silent data mutations, and unversioned training pipelines create catastrophic reproducibility failures. Phase 12 introduces the **Dataset Versioning & Reproducibility Engine** for DataInsight AI.

> **Core Axiom**: Every dataset, analysis profile, empirical ML experiment, model artifact, XAI attribution, and What-If scenario must be traceable to an exact, canonical dataset version (`DS-XXXX`) and an immutable 64-character lowercase SHA-256 fingerprint.

### Key Guarantees
1. **Content-Addressable Determinism**: Identical dataset contents produce identical 64-character SHA-256 fingerprints, regardless of column ordering or physical file names.
2. **Sequential Semantic Identification**: Canonical datasets are assigned human-readable sequential identifiers (`DS-0001`, `DS-0002`, ...).
3. **Strict Idempotency & Immutability**: Registering an identical dataset multiple times returns the existing record without incrementing version counters or creating duplicate rows.
4. **Metadata Isolation**: Raw dataset files are **never** stored inside SQLite; only metadata, schema definitions, statistical distributions, quality scores, risk summaries, and lineage records are indexed.
5. **End-to-End Downstream Provenance**: Every experiment (`EXP-XXXX`), What-If scenario (`WI-XXXX`), and Leakage Guardian scan is linked bidirectionally to its base dataset version.

---

## 2. Architecture & Database Design

### Registry Database: `data/registry.db`
All version metadata and lineage relationships are stored in SQLite using indexed schema structures.

```mermaid
erDiagram
    DATASET_VERSIONS {
        text version_id PK "DS-XXXX"
        text dataset_hash "64-char hex SHA-256"
        text schema_hash "64-char hex SHA-256"
        text source_filename "Original file name"
        text created_at "ISO-8601 UTC timestamp"
        text parent_version_id FK "DS-XXXX or NULL"
        integer row_count "Number of rows"
        integer column_count "Number of columns"
        real quality_score "Overall score (0-100)"
        text tags_json "JSON array of tags"
        text notes "User description"
        text schema_summary_json "Column names, dtypes, nulls"
        text profile_snapshot_json "Statistical summary snapshot"
        text risk_snapshot_json "Risk score and risk flags"
        text metadata_json "Engine metadata"
    }

    LINEAGE_LINKS {
        integer link_id PK "Auto-incrementing ID"
        text source_type "dataset_version"
        text source_id "DS-XXXX"
        text relationship "TRAINED_EXPERIMENT | DERIVED_WHAT_IF | SCANNED_LEAKAGE | PARENT_OF"
        text target_type "experiment | what_if_scenario | leakage_scan | dataset_version"
        text target_id "EXP-XXXX | WI-XXXX | SCAN-XXXX | DS-XXXX"
        text created_at "ISO-8601 UTC timestamp"
    }

    DATASET_VERSIONS ||--o{ LINEAGE_LINKS : "tracks provenance"
```

---

## 3. Fingerprinting Specification

### 3.1 Content Fingerprint (`dataset_hash`)
Computes an immutable 64-character lowercase hexadecimal SHA-256 hash that is strictly invariant to column permutation:
1. Column names are alphabetically sorted.
2. The DataFrame is re-indexed by the sorted columns.
3. Missing values (`NaN`, `None`, `<NA>`) are normalized to a canonical sentinel `__NULL__`.
4. Floating-point numbers are standardized to `%.8g` to prevent platform-specific precision discrepancies.
5. The resulting tabular matrix is serialized to canonical UTF-8 CSV bytes.
6. The byte stream is hashed using `hashlib.sha256().hexdigest().lower()`.

### 3.2 Schema Fingerprint (`schema_hash`)
Computes an immutable 64-character lowercase hexadecimal SHA-256 hash reflecting column topology:
1. Column names are alphabetically sorted.
2. Each column is paired with its stringified NumPy/Pandas dtype.
3. A canonical JSON structure `[{"col": name, "dtype": dtype}, ...]` is serialized with sorted keys.
4. The JSON byte stream is hashed with SHA-256.
5. Invariant to data value modifications if structural types and names remain identical.

---

## 4. Dataset Comparison & Semantic Diff Engine

The comparison engine (`DatasetVersionRegistry.compare_versions`) evaluates two registered versions (`version_a` vs. `version_b`) and outputs:

| Delta Dimension | Calculation & Output |
| :--- | :--- |
| **Content Identity** | `content_changed: bool` (`ver_a.dataset_hash != ver_b.dataset_hash`) |
| **Schema Identity** | `schema_changed: bool` (`ver_a.schema_hash != ver_b.schema_hash`) |
| **Row Count Delta** | `row_count_delta: int` (`ver_b.row_count - ver_a.row_count`) |
| **Column Count Delta** | `column_count_delta: int` (`ver_b.column_count - ver_a.column_count`) |
| **Added Columns** | List of column names present in Version B but absent in Version A |
| **Removed Columns** | List of column names present in Version A but absent in Version B |
| **Type Changes** | Map of `{col: {from_type: typeA, to_type: typeB}}` |
| **Quality Score Delta** | Numeric score difference (`round(quality_b - quality_a, 2)`) |
| **Risk Score Delta** | Numeric risk difference (`round(risk_b - risk_a, 2)`) |

---

## 5. Subsystem Integration & Traceability

### 5.1 Empirical ML Experiment Runner
When `ExperimentRunner.run_experiment_on_dataframe` executes:
- Automatically registers the DataFrame in `DatasetVersionRegistry` (or resolves the existing `DS-XXXX` ID if identical).
- Sets `report["dataset_version_id"] = version_id` and `report["dataset_hash"] = dataset_hash`.
- Updates `ExperimentRegistry` index in `data/experiments/registry.json` with `dataset_version_id`.
- Automatically records a provenance link:
  `source_type="dataset_version"`, `source_id="DS-XXXX"`, `relationship="TRAINED_EXPERIMENT"`, `target_type="experiment"`, `target_id="EXP-XXXX"`.

### 5.2 What-If Simulation Engine
When `WhatIfSimulationService.run_simulation` executes:
- Receives `base_dataset_version_id` and `base_dataset_hash`.
- Emits them in the simulation response payload.
- Automatically records a provenance link:
  `source_type="dataset_version"`, `source_id="DS-XXXX"`, `relationship="DERIVED_WHAT_IF"`, `target_type="what_if_scenario"`, `target_id="WI-XXXX"`.

### 5.3 Leakage Guardian & Deep Profiling
- `POST /api/analyze` automatically attaches a `dataset_version` envelope (`version_id`, `dataset_hash`, `schema_hash`, `created_at`).
- `POST /api/leakage/scan` attaches `dataset_version_id` and records `SCANNED_LEAKAGE` lineage.

---

## 6. REST API Endpoints Reference

| Method | Endpoint | Description | Query / Body Params |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/datasets/versions` | Register or resolve a canonical dataset version | `file: UploadFile`, `tags: str`, `notes: str`, `parent_version_id: str` |
| `GET` | `/api/datasets/versions` | List all registered dataset versions | `limit: int = 100`, `offset: int = 0` |
| `GET` | `/api/datasets/versions/{version_id}` | Retrieve version details and snapshot metadata | Path: `version_id` (`DS-XXXX`) |
| `GET` | `/api/datasets/compare` | Compute semantic difference between two versions | `version_a: str`, `version_b: str` |
| `GET` | `/api/datasets/versions/{version_id}/lineage` | Retrieve full upstream and downstream lineage links | Path: `version_id` (`DS-XXXX`) |

---

## 7. CLI Subcommands Reference

The unified CLI (`main.py`) now provides 20 total commands, including 3 dedicated versioning tools:

### 1. Register / Fingerprint Dataset
```bash
python main.py version --file data/synthetic_dataset.csv --tags baseline,production --notes "Audited canonical dataset"
```
**Output**:
```text
============================================================
 DATASET VERSION REGISTERED
============================================================
Version ID   : DS-0001
Filename     : data/synthetic_dataset.csv
Content SHA  : 3d002996041a113ca2bc09a4ebdd972c3d0f04c6a85f401cb160c871239f5569
Schema SHA   : 41b2ff6a6feef2b6e156ca010b957cf296568297b415b3992b8d002f2320b9e8
Dimensions   : 200 rows x 29 columns
Quality Score: 87.5
============================================================
```

### 2. List Registered Versions
```bash
python main.py list-versions
```
**Output**: Formatted tabular grid showing `Version ID`, `Filename`, `Rows`, `Cols`, `Created At`, and truncated SHA-256 fingerprint.

### 3. Compare Two Dataset Versions
```bash
python main.py compare-versions DS-0001 DS-0002
```
**Output**: Detailed structural and statistical delta analysis with added/removed columns, row count diff, and quality delta.

---

## 8. React UI: "Version History" Tab

The React Single Page Application includes a dedicated **Version History & Lineage** tab:
1. **Interactive Comparison Bar**: Select Version A and Version B from dropdowns to view row deltas, column additions/deletions, type transitions, and quality score variations.
2. **Content-Addressable Registry Table**: Displays all registered versions with badge tags, row/column counts, timestamps, and 1-click SHA-256 hash copy buttons.
3. **Details & Lineage Modal**: Visualizes content hash, schema hash, and complete downstream lineage records (experiments, What-If runs, and leakage scans).

---

## 9. Backward Compatibility & Integrity

- **Pre-Phase 12 Experiments**: Existing experiments stored in `data/experiments/registry.json` prior to Phase 12 lack `dataset_version_id`. They load safely with default `null` values without raising errors or fabricating history.
- **Strict Schema Preservation**: Canonical V1 (28 features) and V2 (60 features) remain 100% unaltered.
- **Zero Raw Data Stored in Database**: SQLite database size remains lightweight and strictly bound to metadata.
