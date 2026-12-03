# PHASE 20 — DATA REQUIREMENT INTELLIGENCE

## 1. Executive Summary

Phase 20 introduces the **Data Requirement Intelligence Engine** within DataInsight AI. It acts as the canonical bridge between understanding a user's problem (Phase 19 `ProblemSpecification`) and discovering candidate datasets (Phase 21):

```text
User Problem (Natural Language)
              ↓
  Phase 19: Problem Intelligence Engine
              ↓
  ProblemSpecification (Canonical Contract v1.0)
              ↓
  Phase 20: Data Requirement Intelligence Engine
              ↓
  DatasetRequirementSpecification (DRS v1.0)
              ↓
  Phase 21: Dataset Discovery & Aggregation
```

### Strict Scientific Boundaries
Phase 20 is strictly a **Requirement Engine**:
- **No dataset search, web crawling, scraping, or source ranking** (deferred to Phase 21).
- **No automatic algorithm selection or training** (Random Forest, XGBoost, etc.).
- **No universal sample-size dogmas** (e.g. "binary classification requires 10,000 rows" is prohibited).
- **Decoupled temporal requirements from data modality**: A 30-day prediction horizon or historical billing records do NOT make a problem `TIME_SERIES`; modality remains `TABULAR`.
- **Anti-hallucination guarantee**: Unspecified attributes remain `UNKNOWN` rather than fabricated.

---

## 2. Architecture & Modules

Housed under `src/ml/data_requirements/` and coordinated via `DataRequirementService`:

```text
src/
├── ml/
│   └── data_requirements/
│       ├── __init__.py
│       ├── requirement_schema.py            # Enums, Pydantic models for DRS v1.0
│       ├── task_requirement_extractor.py    # Paradigm & task family extraction
│       ├── entity_requirement_extractor.py  # Primary & secondary entity definitions
│       ├── feature_requirement_extractor.py # Semantic feature concept modeling
│       ├── target_requirement_extractor.py  # Target cardinality & RL environment requirements
│       ├── label_requirement_extractor.py   # Ground-truth availability & annotation expectations
│       ├── temporal_requirement_mapper.py   # Horizons, lookbacks, frequencies (decoupled from modality)
│       ├── spatial_requirement_extractor.py # Spatial levels, GPS, administrative boundaries
│       ├── modality_requirement_mapper.py   # Tabular, time-series, text, image, multimodal
│       ├── granularity_analyzer.py          # Observation unit & aggregation levels
│       ├── sample_size_analyzer.py          # Task-aware heuristics with scientific caveats
│       ├── quality_requirement_analyzer.py  # Missingness, duplicates, noise tolerances
│       ├── freshness_analyzer.py            # Update frequency & streaming vs snapshot
│       ├── provenance_analyzer.py           # Governance, lineage, and licensing requirements
│       ├── compatibility_analyzer.py        # Multi-table join keys & schema alignment
│       ├── conflict_detector.py             # Logical contradiction detection (CONF-001..003)
│       ├── readiness_analyzer.py            # COMPLETE, PARTIALLY_SPECIFIED, NEEDS_CLARIFICATION
│       └── requirement_formulator.py        # Master orchestrator & iterative refinement workflow
├── services/
│   └── data_requirement_service.py         # SQLite persistence & registry (data/registry.db)
```

---

## 3. Canonical DatasetRequirementSpecification (DRS v1.0)

| Field | Type | Description |
|---|---|---|
| `schema_version` | `str` | `"1.0"` canonical contract version for Phase 21 consumption |
| `requirement_id` | `str` | Sequential deterministic identifier (e.g. `DRS-0001`) |
| `problem_id` | `str` | Lineage link to source Phase 19 `ProblemSpecification` |
| `requirement_summary` | `str` | Concise high-level summary of data requirements |
| `data_acquisition_objective`| `str` | Concrete data acquisition or synthesis objective |
| `requirement_readiness` | `str` | `COMPLETE`, `PARTIALLY_SPECIFIED`, `NEEDS_CLARIFICATION`, `INSUFFICIENT_INFORMATION` |
| `overall_confidence` | `float` | Composite confidence score ($0.0 \dots 1.0$) |
| `ml_paradigm` | `str` | `SUPERVISED_LEARNING`, `UNSUPERVISED_LEARNING`, `SEMI_SUPERVISED`, `REINFORCEMENT_LEARNING`, etc. |
| `task_type` | `str` | Specific task (e.g. `BINARY_CLASSIFICATION`, `CLUSTERING`, `TIME_SERIES_FORECASTING`) |
| `entities` | `List[EntityRequirement]` | Modeled entities with identifier requirements (`UNIQUE_KEY`, `SURROGATE`) |
| `features` | `List[FeatureRequirement]` | Feature concepts with semantic types and expected roles |
| `target_requirements` | `TargetRequirement` | Target concept, cardinality, data type, availability, horizon |
| `rl_requirements` | `Optional[RLRequirement]` | State, action, reward, and transition structure for RL tasks |
| `label_requirements` | `LabelRequirementSpec` | Ground truth expectations, annotation needs, weak/pseudo label feasibility |
| `temporal_requirements` | `TemporalRequirementSpec`| Horizons, lookback windows, frequencies, leakage constraints |
| `spatial_requirements` | `SpatialRequirementSpec` | Geographic scope (`GPS`, `CITY`, `STATE`) |
| `modality_requirements` | `ModalityRequirementSpec`| `TABULAR`, `TIME_SERIES`, `TEXT`, `IMAGE`, `MULTIMODAL` |
| `granularity_requirements` | `GranularityRequirementSpec`| Row entity, observation unit, aggregation level |
| `sample_size_guidance` | `SampleSizeGuidance` | Min/preferred rows with explicit heuristic assumptions & caveats |
| `quality_requirements` | `DataQualityRequirements` | Missingness, key uniqueness, label noise, timestamp integrity |
| `freshness_requirements` | `DataFreshnessRequirement`| Max age, update frequency, snapshot vs stream |
| `provenance_requirements`| `ProvenanceRequirement` | Source transparency, lineage, versioning, reproducibility |
| `license_requirements` | `LicenseRequirement` | Commercial vs research use, access restrictions |
| `compatibility_requirements`| `CompatibilityRequirement`| Multi-table join keys, cardinality, temporal joins |
| `discovery_constraints` | `DiscoveryConstraints` | Structured filter contract ready for Phase 21 query generators |
| `conflicts` | `List[RequirementConflict]` | Contradictions detected across requirements |
| `refinement_history` | `List[RefinementAuditStep]`| Audit trail of user-applied clarifications |

---

## 4. Key Behavioral Rules & Modality Semantics

### 4.1 Temporal Requirement ≠ Data Modality
- Primary Verification Example: `"I want to predict whether customers will leave within 30 days using their usage history."`
- Yields:
  - `ml_paradigm`: `SUPERVISED_LEARNING`
  - `task_type`: `BINARY_CLASSIFICATION`
  - `data_modality`: **`TABULAR`**
  - `temporal_requirements.has_temporal_component`: `true`
  - `temporal_requirements.prediction_horizon`: `"within 30 days"`
  - Modality does **not** hallucinate `TIME_SERIES` unless explicit sequential or stream evidence exists.

### 4.2 Feature Datatype Inference Safety
- **Core Principle**: *"A generic feature concept does not establish a concrete datatype."*
- Generic concepts (such as `usage history`, `billing history`, `activity patterns`, `customer login events`) default to `data_type: UNKNOWN`.
- Concrete datatypes (`NUMERIC`, `CATEGORICAL`, `DATETIME`) are inferred **only** when supported by explicit source evidence:
  - `"monthly numeric usage totals"` → `NUMERIC`
  - `"subscription type"` → `CATEGORICAL`
  - `"signup date"` → `DATETIME`
  - `"customer login events"` → `UNKNOWN` (not automatically `NUMERIC`, preserves event/stream representation candidates)
- Features provide `acceptable_representations` (e.g. `["aggregated_features", "event_history", "temporal_features"]`) as planning possibilities rather than forcing unverified concrete datatypes.

### 4.3 Sample-Size Inference Safety
- **Core Principle**: *"Sample-size planning estimates are not guarantees of statistical sufficiency."*
- Universal dogmas and arbitrary fixed defaults (such as `300/1200` rows) are strictly prohibited and eliminated.
- The system distinguishes four clear states:
  1. `USER_SPECIFIED`: Preserves explicit user constraints (e.g. `"I need at least 5000 customer records"` → `5000`, `basis: USER_SPECIFIED`).
  2. `HEURISTIC_PLANNING_GUIDANCE`: Generated **only** when explicit, detailed assumptions (e.g. >= 3 explicit features + stated class imbalance/prevalence) exist in the problem specification.
  3. `OBSERVATION_COUNT_GUIDANCE`: For time-series tasks with explicit sampling resolution (e.g. hourly, 15m), maintaining sequence vs. observation distinctions.
  4. `UNKNOWN`: For generic problems (including the primary customer churn example), where lack of predictor count, churn prevalence, model complexity, and tolerance precludes a defensible sample size. Returns `minimum_samples: None`, `preferred_samples: None`, `basis: UNKNOWN`, with an explicit scientific rationale and planning factors.

### 4.4 Unsupervised & RL Target Separation
- For `CLUSTERING` or `ANOMALY_DETECTION`: `target_required = NOT_REQUIRED`, `labels_required = NOT_REQUIRED`.
- For `REINFORCEMENT_LEARNING`: Formulates `RLRequirement` (state, action, reward signal, transition dynamics) rather than forcing an ordinary classification target.

### 4.5 Conflict Detection
- `CONF-001`: Real-time deployment requested with static snapshot dataset constraint.
- `CONF-002`: Unsupervised task with active supervised target specification.
- `CONF-003`: Modality mismatch (e.g. image modality with tabular-only features).

---

## 5. Persistence & Lineage

Specifications are stored in `data/registry.db` under table `dataset_requirements`:

```sql
CREATE TABLE IF NOT EXISTS dataset_requirements (
    requirement_id TEXT PRIMARY KEY,
    problem_id TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    readiness TEXT NOT NULL,
    overall_confidence REAL NOT NULL,
    requirement_json TEXT NOT NULL,
    FOREIGN KEY (problem_id) REFERENCES problem_specifications(problem_id)
);
```

Lineage is strictly preserved:
```text
ProblemSpecification (PI-0001)
         │
         │ [DERIVED_FROM]
         ▼
DatasetRequirementSpecification (DRS-0001)
```

---

## 6. REST API Endpoints

- `POST /api/data-requirements/generate`: Transforms a ProblemSpecification into a DRS v1.0.
- `GET /api/data-requirements`: Lists historical requirement specifications summary.
- `GET /api/data-requirements/{requirement_id}`: Retrieves complete DRS by ID.
- `GET /api/data-requirements/problem/{problem_id}`: Retrieves DRS linked to a problem.
- `POST /api/data-requirements/{requirement_id}/refine`: Non-destructively refines requirements.
- `GET /api/data-requirements/{requirement_id}/conflicts`: Returns detected requirement conflicts.
- `GET /api/data-requirements/{requirement_id}/questions`: Returns clarification questions.

---

## 7. CLI Commands

```bash
# Generate requirements from a problem
python main.py generate-requirements --problem-id PI-0001

# List historical requirement specifications
python main.py list-requirements

# Inspect full requirement details
python main.py show-requirements DRS-0001

# Refine requirements with follow-up clarification
python main.py refine-requirements DRS-0001 --refinement "Prediction horizon is 30 days and dataset is fully labeled."
```

---

## 8. Phase 21 Contract

Phase 21 (Dataset Discovery) consumes `DatasetRequirementSpecification` directly. It queries:
- `modality_requirements.primary_modality`
- `domain` and `subdomain`
- `entities` (e.g. customer, transaction, sensor)
- `features` (semantic concepts)
- `target_requirements`
- `temporal_requirements`
- `spatial_requirements`
- `quality_requirements`
- `license_requirements`
- `discovery_constraints` (machine-readable search queries and provider filters)

---

## 9. PHASE 20 SEMANTIC CORRECTION REPORT

### 1. Issue 1 — Sample-Size Inference
- **Problem**: For generic problems lacking predictor dimensions, event prevalence, and evaluation design (such as `"predict whether customers will leave within 30 days using their usage history"`), the engine previously produced arbitrary fixed defaults (`minimum_samples: 300`, `preferred_samples: 1200`) labeled simply as `HEURISTIC`.
- **Audit Standard**: Labeling arbitrary numbers as `HEURISTIC` does not make them scientifically defensible. Universal sample-size defaults are prohibited.
- **Before Behavior**:
  - `minimum_samples`: `300`
  - `preferred_samples`: `1200`
  - `sample_size_basis`: `HEURISTIC`
- **Corrected Behavior**:
  - `minimum_samples`: `None` (representing `UNKNOWN`)
  - `preferred_samples`: `None` (representing `UNKNOWN`)
  - `sample_size_basis`: `UNKNOWN`
  - `sample_size_status`: `UNKNOWN`
  - `rationale`: `"The problem description does not provide sufficient information to derive a defensible sample-size estimate."`
  - `sample_size_assumptions`: Explicitly enumerates missing statistical planning considerations (feature complexity, minority event frequency, out-of-time validation splits, desired power).
  - Explicit user requirements (e.g. `"at least 5000 customer records"`) are preserved as `USER_SPECIFIED`.
  - Heuristic planning guidance (`HEURISTIC_PLANNING_GUIDANCE`) is produced only when explicit, detailed assumptions (>= 3 explicit predictors and stated class imbalance/prevalence) exist in the problem specification.

### 2. Issue 2 — Feature Datatype Inference
- **Problem**: The phrase `"usage history"` was automatically mapped to `semantic_type: NUMERIC` and `data_type: NUMERIC` because `"usage"` was included in generic numeric keywords.
- **Audit Standard**: *"A generic feature concept does not establish a concrete datatype."* Usage history could be an event log, temporal sequence, categorical activity states, or relational tables.
- **Before Behavior**:
  - `concept`: `"usage history"`
  - `semantic_type`: `NUMERIC`
  - `data_type`: `NUMERIC`
- **Corrected Behavior**:
  - `concept`: `"usage history"`
  - `expected_role`: `PREDICTOR`
  - `requiredness`: `USEFUL`
  - `semantic_type`: `UNKNOWN`
  - `data_type`: `UNKNOWN`
  - `acceptable_representations`: `["aggregated_features", "event_history", "temporal_features"]`
  - Concrete datatypes (`NUMERIC`, `CATEGORICAL`, `DATETIME`) are inferred **only** when supported by explicit source evidence (e.g. `"monthly numeric usage totals"` → `NUMERIC`, `"subscription type"` → `CATEGORICAL`, `"signup date"` → `DATETIME`, `"customer login events"` → `UNKNOWN` / event candidate).

### 3. Files Modified
1. `src/ml/data_requirements/requirement_schema.py`:
   - Added `HEURISTIC_PLANNING_GUIDANCE` and `USER_SPECIFIED` to `SampleSizeBasis`.
   - Added `rationale: str` and updated default status to `"UNKNOWN"` in `SampleSizeGuidance`.
   - Added `acceptable_representations: List[str]` to `FeatureRequirement`.
2. `src/ml/data_requirements/sample_size_analyzer.py`:
   - Eliminated fixed universal `300/1200` defaults.
   - Implemented regex recognition for user constraints preserving `USER_SPECIFIED`.
   - Added conditional `HEURISTIC_PLANNING_GUIDANCE` only when detailed features + prevalence assumptions exist.
   - Generic classification problems safely return `UNKNOWN` with non-dogmatic planning rationale.
3. `src/ml/data_requirements/feature_requirement_extractor.py`:
   - Removed generic words (`"usage"`, `"history"`) from numeric keywords.
   - Protected event concepts (`"event"`) from premature numeric coercion.
   - Enforced explicit evidence requirements for `NUMERIC`, `CATEGORICAL`, and `DATETIME`.
   - Populated `acceptable_representations` for planning flexibility.
4. `tests/test_data_requirements.py`:
   - Updated existing sample size tests to assert `UNKNOWN` for generic specifications.
   - Added Group W containing dedicated tests S1–S5 (Sample Size) and F1–F5 (Feature Datatype) plus primary specification verification.
5. `docs/PHASE_20_DATA_REQUIREMENT_INTELLIGENCE.md`:
   - Documented sample-size and feature datatype inference safety guidelines and appended this correction report.

### 4. Tests Added & Executed
- **Test S1**: Generic churn problem produces `minimum_samples=None`, `basis=UNKNOWN` (no 300/1200 fallback).
- **Test S2**: Explicit prompt (`"at least 5000 labeled customer records"`) produces `minimum_samples=5000`, `basis=USER_SPECIFIED`.
- **Test S3**: Generic customer classification produces `basis=UNKNOWN` with no universal minimum.
- **Test S4**: Multi-feature + imbalanced default prediction activates `HEURISTIC_PLANNING_GUIDANCE` with caveat.
- **Test S5**: Multi-prompt sweep verifying no generic classification silently receives 300/1200.
- **Test F1**: Generic `"usage history"` produces `data_type=UNKNOWN`, `role=PREDICTOR`, `requiredness=USEFUL`.
- **Test F2**: `"monthly numeric usage totals"` produces `data_type=NUMERIC`.
- **Test F3**: `"customer login events"` produces `data_type=UNKNOWN` (not automatically `NUMERIC`).
- **Test F4**: `"subscription type"` produces `data_type=CATEGORICAL`.
- **Test F5**: `"signup date"` produces `data_type=DATETIME`.
- **Primary Churn Verification**: Customer churn within 30 days using usage history maintains `TABULAR` modality, `has_temporal_component=True`, `usage_history` as `UNKNOWN` datatype, and `sample_size_basis=UNKNOWN`.

### 5. Verification Results
- **Phase 20 Test Suite**: `53/53 PASSED` (`python -m pytest tests/test_data_requirements.py -q`)
- **Phase 19 + Phase 20 Integration Suite**: `99/99 PASSED` (`python -m pytest tests/test_problem_intelligence.py tests/test_data_requirements.py -q`)
- **Full Repository Suite**: `346/346 PASSED` (`python -m pytest -q` across all 20 phases, zero regressions)
- **Frontend Production Build**: `PASSED` (`npm run build` in `frontend/`, 2,759 modules transformed, 0 errors)

### 6. Final Readiness
**Status**: `READY_FOR_PHASE_21`
All semantic correction criteria have been rigorously met. Phase 20 is completely locked and ready to feed the Phase 21 Dataset Discovery engine.
