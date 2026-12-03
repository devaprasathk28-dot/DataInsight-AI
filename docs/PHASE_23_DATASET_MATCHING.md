# Phase 23 — Problem–Dataset Matching Intelligence Engine

## 1. Primary Objective

The **Problem–Dataset Matching Intelligence Engine** provides transparent, evidence-backed, granular compatibility evaluation between a machine learning problem's requirements and verified dataset candidates.

The engine answers one fundamental scientific question:
> **"Does this verified dataset satisfy the explicit data requirements of this machine learning problem, on what specific dimensions, based on which verified evidence, with what gaps, and under what conditions?"**

Phase 23 operates strictly after **Dataset Verification (Phase 22)** and before **Algorithm Recommendation & Model Prototyping (Phases 24 & 25)**:

$$\text{Problem (Phase 19)} \longrightarrow \text{Requirements (Phase 20)} \longrightarrow \text{Discovery (Phase 21)} \longrightarrow \text{Verification (Phase 22)} \longrightarrow \mathbf{\text{Matching (Phase 23)}} \longrightarrow \text{Lineage Audit} \longrightarrow \text{Phase 24}$$

---

## 2. Strict Architectural Boundaries & Non-Goals

Phase 23 maintains strict boundaries:
1. **NO Ranking or Winner Selection**: Candidates are evaluated independently. No dataset is declared "best", "winner", or "top pick".
2. **NO Quality or Suitability Scoring**: Coverage metrics measure requirement satisfaction percentages, never single synthetic quality scores.
3. **NO Model Training or Benchmarking**: No algorithm execution, feature selection, or validation runs (deferred to Phases 24/25).
4. **NO Unconstrained Semantic Guessing**: Feature matching uses controlled token-level synonym dictionaries with structural modifier guards and explicit documentation backing.
5. **Independent Batch Matching**: In batch matching, each candidate is matched strictly against the requirement specification in isolation; there is zero cross-candidate comparison.
6. **Strict Evidence Lineage**: Every match determination links back directly to a Phase 20 requirement and Phase 22 verified evidence ID (`EVID-XXXX`).

---

## 3. Core Data Models (`match_schema_version = "1.0"`)

### `DatasetMatchRecord` (`MAT-XXXX`)
The root canonical matching record:
- `match_id`: `MAT-XXXX` (sequential or hash-based auditable identifier)
- `problem_id`: `PI-XXXX` (Phase 19 lineage link)
- `requirement_id`: `DRS-XXXX` (Phase 20 lineage link)
- `candidate_id`: `CAND-XXXX` (Phase 21 lineage link)
- `verification_id`: `VER-XXXX` (Phase 22 lineage link)
- `version_index`: Integer version tracking (starts at 1, increments monotonically on refresh)
- `match_status`: `COMPATIBLE`, `PARTIALLY_COMPATIBLE`, `INCOMPATIBLE`, `INSUFFICIENT_EVIDENCE`, `CONDITIONAL`
- `requirement_evaluations`: List of granular `RequirementEvaluation` entries
- `feature_evaluations`: List of fine-grained `FeatureEvaluationItem` entries
- `coverage_summary`: Transparent `CoverageMetrics` structure
- `hard_constraints`: Blocking requirement evaluation subset
- `soft_requirements`: Non-blocking requirement evaluation subset
- `unknown_requirements`: Unverified requirement subset
- `blocking_issues`: Human-readable list of blocking failure descriptions
- `missing_information`: Gaps and unverified attributes
- `conditional_requirements`: Operational conditions (e.g. auth credentials needed)
- `conflicts_affecting_match`: Verification conflicts impacting determinations
- `evidence_summary`: Snapshot of cited candidate identity and evidence counts
- `explanation`: Auditable structured markdown breakdown
- `provenance_chain`: Full cryptographic lineage dictionary

---

## 4. Requirement Evaluation Matrix (`RequirementEvaluation`)

Each requirement from Phase 20 is individually evaluated:
- `evaluation_id`: Unique identifier (e.g., `MAT-0001-FEAT-001`)
- `requirement_key`: Target requirement attribute key (e.g., `target.variable`, `modality.primary`, `license.compatibility`)
- `requirement_category`: Category enum (`IDENTITY`, `TASK`, `PARADIGM`, `ENTITY`, `FEATURES`, `TARGET`, `LABEL`, `TEMPORAL`, `SPATIAL`, `MODALITY`, `GRANULARITY`, `SAMPLE_SIZE`, `QUALITY`, `FRESHNESS`, `PROVENANCE`, `LICENSE`, `ACCESSIBILITY`, `FORMAT`, `SCHEMA`, `JOIN_REQUIREMENTS`, `ACQUISITION`)
- `requirement_value`: Expected requirement value from DRS
- `dataset_value`: Observed or verified attribute value
- `evaluation_status`: `SATISFIED`, `PARTIALLY_SATISFIED`, `NOT_SATISFIED`, `UNKNOWN`, `CONFLICTING`, `NOT_APPLICABLE`
- `is_blocking`: Boolean flag indicating if requirement is a hard constraint
- `confidence`: Confidence score in evaluation $[0.0, 1.0]$
- `rationale`: Descriptive evidence-backed justification
- `evidence_ids`: List of Phase 22 evidence IDs (`EVID-XXXX`) cited
- `unknown_reason`: Explicit rationale if status is `UNKNOWN`

---

## 5. Feature Matching Intelligence (`FeatureMatcher`)

Feature matching uses conservative token-level matching guarded against structural and semantic modifier collisions:
1. **Exact Match**: Case-insensitive alphanumeric matching against verified columns (`confidence = 1.0`).
2. **Explicit Documentation Semantic Match**: Direct documentation excerpts linking column name to requirement concept (`confidence = 0.90`).
3. **Controlled Synonym Matching**: Controlled token-level synonym dictionary covering validated domain concepts (churn, usage, price, income, age, tenure, credit score, balance, timestamp, location) (`confidence = 0.85`).
4. **Structural Disqualifiers**:
   - **ID Disqualifiers**: Column names with `_id`, `_identifier`, `_key`, `_guid`, `_hash` are disqualified from matching conceptual features (e.g., `location` vs `location_id` $\to$ `NO_MATCH`; `transaction amount` vs `transaction_id` $\to$ `NO_MATCH`).
   - **Discretization Modifiers**: Column names with `_group`, `_bin`, `_tier`, `_range` are classified as `PARTIAL_MATCH` (e.g., `customer age` vs `age_group` $\to$ `PARTIALLY_SATISFIED`), never exact or full semantic match.
   - **Estimation Modifiers**: Column names with `_probability`, `_prob`, `_score`, `_prediction` do not match ground-truth concept requirements (e.g., `customer churn` vs `churn_probability` $\to$ `NO_MATCH` / `PARTIAL`).
   - **Aggregation vs Sequence**: Aggregate scalar counts (e.g., `usage_count`) do not satisfy sequential/temporal requirements (e.g., `usage_history` $\to$ `PARTIAL` or `NO_MATCH`).
5. **Partial Match**: Substring / token overlap excluding generic entity modifiers (`confidence = 0.65`).
6. **No Match / Unknown**: Schema unverified $\to$ `UNKNOWN`; Column absent $\to$ `NOT_SATISFIED`.

---

## 6. Target & Paradigm Matching (`TargetMatcher`)

- **Supervised Learning**: Requires confirmed target column and matching data type/cardinality.
- **Unsupervised Learning**: Target variable is explicitly `NOT_APPLICABLE` and does not cause evaluation failure.
- **Reinforcement Learning**: Validates state/action/reward structure evidence.
- **Negative Rule**: Columns simply named `"target"` or `"churn"` without documented evidence are NOT automatically accepted as verified targets.

---

## 7. Modality, Temporal, Spatial & Volume Matching (`ModalityTemporalMatcher`)

- **Modality**: Validates primary modality (Tabular, Text, Image, Audio, Time-Series).
- **Negative Rule**: Historical timestamp columns alone do NOT satisfy time-series sequential modality requirements without temporal structure evidence.
- **Spatial**: Evaluates coordinate columns, bounding boxes, and spatial granularity.
- **Sample Size**: Compares verified row counts against DRS minimum thresholds. Unknown size $\to$ `UNKNOWN` (never treated as failure).

---

## 8. Governance, License & Access Matching (`GovernanceMatcher`)

- **License Compatibility**: Evaluates open domain and commercial use permissions based on verified SPDX tags.
- **Negative Rule**: A public URL with an unverified license does NOT imply open or commercial rights.
- **Accessibility**: Verifies public access vs authentication requirements. `AUTH_REQUIRED` yields `CONDITIONAL` match status when authentication is permitted by constraints.

---

## 9. Transparent Coverage Metrics (`CoverageMetrics`)

Metrics compute transparent percentages without synthetic score weights:
- `total_requirements`: Count of all requirements evaluated
- `evaluated_count`: Count excluding `NOT_APPLICABLE`
- `satisfied_count`: Count of `SATISFIED` requirements
- `partially_satisfied_count`: Count of `PARTIALLY_SATISFIED` requirements
- `not_satisfied_count`: Count of `NOT_SATISFIED` requirements
- `unknown_count`: Count of `UNKNOWN` requirements
- `conflicting_count`: Count of `CONFLICTING` requirements
- `coverage_percentage`: $\frac{\text{satisfied}}{\text{evaluated}} \times 100\%$
- `evidence_coverage_percentage`: $\frac{\text{satisfied} + \text{partially\_satisfied}}{\text{evaluated}} \times 100\%$

---

## 10. Deterministic Match Status Decision Matrix

The overall `match_status` is determined deterministically according to this strict priority matrix:

| Priority | Condition / Trigger | Deterministic Match Status | Rationale & Pipeline Impact |
|:---:|:---|:---:|:---|
| **1** | $\ge 1$ blocking requirement is `NOT_SATISFIED` | `INCOMPATIBLE` | Hard constraint failed (e.g., missing required target in supervised learning, incompatible modality, license prohibited). Cannot be used. |
| **2** | $\ge 1$ blocking requirement is `UNKNOWN`, or $\ge 3$ requirements are `UNKNOWN`, or $\text{Satisfied} = 0$ with unknowns | `INSUFFICIENT_EVIDENCE` | Verification evidence is incomplete on critical dimensions. Requires manual or targeted inspection. |
| **3** | No blocking failures, but operational prerequisite exists (e.g. `AUTH_REQUIRED`) | `CONDITIONAL` | Usable only after user authenticates with provider credentials. |
| **4** | Gaps exist among soft requirements (`NOT_SATISFIED`), partial matches (`PARTIALLY_SATISFIED`), or minor unverified soft fields | `PARTIALLY_COMPATIBLE` | Core task and target satisfied, but missing some optional features or soft constraints. |
| **5** | All evaluated hard and soft requirements are `SATISFIED` with direct verification evidence | `COMPATIBLE` | Full compliance across all evaluated problem requirements. |

---

## 11. SQLite Persistence Registry (`DatasetMatchingRegistry`)

Relational schema in `data/registry.db`:
- `dataset_matches`: Core match records, statuses, versions, JSON snapshots.
- `requirement_evaluations`: Granular evaluation rows indexed by compound primary key `(match_id, evaluation_id)`.
- `match_evidence_links`: Junction table linking `match_id`, `evaluation_id`, and `evidence_id`.
- `match_conflicts`: Verification conflicts associated with match determinations.
- `match_explanations`: Structured explanation text and audit trails.

---

## 12. REST API Specification (11 Endpoints)

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/dataset-matching/match` | Evaluates compatibility between DRS and verified candidate |
| `GET` | `/api/dataset-matching` | Lists historical match evaluation records |
| `GET` | `/api/dataset-matching/{match_id}` | Retrieves full match record by ID |
| `GET` | `/api/dataset-matching/problem/{problem_id}` | Retrieves all match records for a problem |
| `GET` | `/api/dataset-matching/candidate/{candidate_id}` | Retrieves all match records for a candidate |
| `GET` | `/api/dataset-matching/{match_id}/requirements` | Retrieves detailed requirement evaluation matrix |
| `GET` | `/api/dataset-matching/{match_id}/evidence` | Retrieves cited verification evidence summary |
| `GET` | `/api/dataset-matching/{match_id}/conflicts` | Retrieves verification conflicts impacting match |
| `GET` | `/api/dataset-matching/{match_id}/explanation` | Retrieves human-readable structured explanation |
| `POST` | `/api/dataset-matching/{match_id}/refresh` | Creates a new immutable version snapshot upon re-evaluation |
| `POST` | `/api/dataset-matching/batch` | Evaluates multiple candidates independently (no ranking) |

---

## 13. Frontend UI Dashboard Integration

The React dashboard (`frontend/src/App.jsx`) integrates:
- **Match Dataset Action**: Trigger match evaluation directly from candidate cards.
- **Match Status Badges**: Visual indicators for `COMPATIBLE`, `PARTIALLY_COMPATIBLE`, `INCOMPATIBLE`, `INSUFFICIENT_EVIDENCE`, `CONDITIONAL`.
- **Match Registry Table**: Displays historical match records, lineage links, and coverage percentages.
- **Detailed Match Inspection Modal**: Tabs for Overview, Requirement Evaluation Matrix, Feature Mappings, Evidence Traceability, and Structured Explanation.
- **No Ranking Rule**: UI does not rank or score datasets.

---

## 14. Verification & Testing Audit Summary

| Test Suite | Total Tests | Passed | Failed | Execution Time |
|---|:---:|:---:|:---:|:---:|
| **Phase 23 Dedicated Suite** (`tests/test_dataset_matching.py`) | 116 | 116 | 0 | 11.52s |
| **Phases 19–23 Integrated Suite** | 359 | 359 | 0 | 134.10s |
| **Full Repository Regression** (`python -m pytest -q`) | 606 | 606 | 0 | 442.34s |

### Concrete Frontend Build Results
```text
FRONTEND_BUILD:
PASS

MODULES:
2,759 transformed

ERRORS:
0

OUTPUT:
dist/index.html                     0.49 kB │ gzip:   0.32 kB
dist/assets/index-CMa9YDHl.css     78.12 kB │ gzip:  11.29 kB
dist/assets/index-DsnYMDn_.js   1,097.21 kB │ gzip: 271.77 kB
```

---

## 15. Audit Gate Confirmation

All Phase 23 requirements, adversarial test cases, deterministic status resolution rules, and repository-wide regression suites are verified and passing with 100% compliance.
