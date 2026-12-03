# Phase 26: Problem–Dataset–Algorithm Intelligence

## Executive Summary

Phase 26 implements **Constraint-Driven 3-Way Compatibility Intelligence** across:
1. **Problem Requirements** (Phase 19 `ProblemSpecification` & Phase 20 `DatasetRequirementSpecification`)
2. **Dataset Facts & Relationships** (Phase 21 `DatasetDiscoveryCandidate`, Phase 22 `DatasetVerificationRecord`, Phase 23 `DatasetMatchRecord`, & Phase 24 `DatasetBundleRecord`)
3. **Algorithm & Implementation Capabilities** (Phase 25 `AlgorithmCapabilityRecord` & `AlgorithmImplementationRecord`)

The core engine performs strict, non-ranking, constraint-aware verification across all dimensions. It enforces first-class `UNKNOWN`, `INSUFFICIENT_EVIDENCE`, `CONDITIONAL`, and `CONFLICTING` states, strictly preventing premature promotion to `COMPATIBLE` without verified positive evidence.

---

## Architectural Principles & Strict Invariants

1. **Descriptive, Non-Ranking Intelligence**:
   - Strictly NO ranking, recommendation, leaderboards, AutoML, numeric suitability scores, or empirical performance benchmarking.
   - Evaluates each 3-way triple independently and deterministically based on verified constraints.

2. **First-Class Unknown & Insufficient Evidence**:
   - If an algorithm capability, dataset fact, or problem constraint is unverified or unknown, the system assigns `INSUFFICIENT_EVIDENCE` and emits concrete `unresolved_questions`.
   - Never defaults unknown states to satisfied or compatible.

3. **Protection Against Surrogate Identifier Fallacies**:
   - Explicitly checks for identifier and primary/surrogate key tokens (e.g., `customer_id`, `transaction_id`, `loc_id`).
   - Rejects identifiers masquerading as conceptual features with a clear `INCOMPATIBLE` evaluation.

4. **Multi-Aspect Constraint Compatibility**:
   - Evaluates 12 core dimensions:
     - Learning Paradigm (`PARADIGM_COMPATIBILITY`)
     - Task Type (`TASK_COMPATIBILITY`)
     - Data Modality (`MODALITY_COMPATIBILITY`)
     - Feature & Data Types (`FEATURE_TYPE_COMPATIBILITY`)
     - Categorical Encoding Prerequisites (`ENCODING_COMPATIBILITY`)
     - Target Semantics & Supervision (`TARGET_COMPATIBILITY`)
     - Temporal Sequence & Ordering (`TEMPORAL_COMPATIBILITY`)
     - Spatial Alignment & CRS (`SPATIAL_COMPATIBILITY`)
     - Missing Value Policies (`MISSING_VALUES_COMPATIBILITY`)
     - Feature Scaling / Normalization (`SCALING_COMPATIBILITY`)
     - Dataset Bundle Integrity & Join Risks (`BUNDLE_INTEGRITY`)
     - Implementation Specifics (`IMPLEMENTATION_SPECIFICS`)

5. **Conflict Preservation**:
   - Detects upstream factual conflicts across verification providers and surfaces `CONFLICTING` status with `source_a`, `source_b`, `value_a`, `value_b`, and resolution status.

6. **Immutable Versioned Snapshots**:
   - Freezes exact version snapshots of Problem, DRS, Verification, Match, Bundle, and Algorithm Registry to guarantee auditability and repeatability.

---

## Core Components

- `pda_enums.py`: Enumerations for compatibility states (`COMPATIBLE`, `PARTIALLY_COMPATIBLE`, `CONDITIONAL`, `INCOMPATIBLE`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING`, `NOT_APPLICABLE`), requirement types, and conflict severity.
- `pda_schemas.py`: Canonical Pydantic schemas for analysis requests, requirement evaluations, feature evaluations, target evaluations, capability evaluations, conflicts, unresolved questions, snapshots, and root analysis records.
- `requirement_extractor.py`: Normalized extractor for Problem Specifications and Dataset Requirement Specifications.
- `dataset_adapter.py`: Normalized extractor for Candidate, Verification, Match, and Bundle records.
- `algorithm_adapter.py`: Normalized extractor for Algorithm Capabilities and Implementations.
- `evaluators/`: Modular evaluators executing deterministic constraint checks:
  - `task_evaluator.py`
  - `modality_evaluator.py`
  - `feature_evaluator.py`
  - `target_evaluator.py`
  - `temporal_spatial_evaluator.py`
  - `data_quality_evaluator.py`
  - `bundle_evaluator.py`
  - `implementation_evaluator.py`
- `pda_engine.py`: ProblemDatasetAlgorithmEngine computing composite analysis, precedence resolution, evidence collection, and immutable snapshots.
- `pda_store.py`: SQLite persistence layer storing analyses, evaluations, conflicts, and snapshots with relational cascade querying.
- `problem_dataset_algorithm_service.py`: Service orchestration layer with 15 methods for analysis, sub-component retrieval, search, filter, and refresh.
- `api.py`: 15 canonical REST endpoints under `/api/problem-dataset-algorithm/*` with backwards-compatible `/api/pda/*` aliases.
- `main.py`: 12 CLI commands under `pda-*`.
- `frontend/src/App.jsx`: Interactive Phase 26 UI view.

---

## Verification & Test Results

- **Dedicated Phase 26 Test Suite**: 149 unit, integration, adversarial, property, and boundary tests (`149/149 PASSED`).
- **Phases 19–26 Regression Suite**: 763 tests covering Problem Intelligence through Problem-Dataset-Algorithm Intelligence (`763/763 PASSED`).
- **Full Repository Test Suite**: 1010 total tests across all phases (`1010/1010 PASSED`).
- **Phase Boundary Verification**: All non-goals (ranking, AutoML, metric prediction, fitting) strictly prevented and asserted.
- **Frontend Integration**: Verified and production build passes with zero errors (`npm run build`).

