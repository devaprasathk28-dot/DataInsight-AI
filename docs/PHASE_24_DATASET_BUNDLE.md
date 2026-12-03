# Phase 24 — Dataset Bundle & Compatibility Intelligence

## 1. Overview & Core Philosophy

**Phase 24: Dataset Bundle & Compatibility Intelligence** shifts the intelligence paradigm of the DataInsight AI platform from evaluating isolated datasets (*"Can one dataset satisfy the problem?"*) to evaluating multi-dataset compositions:

> **"Can multiple datasets be safely combined to satisfy complementary requirements that no single dataset can satisfy alone?"**

Phase 24 establishes an evidence-backed compatibility analyzer that evaluates combinations of 2 to 10 verified candidate datasets.

### Strict Phase 24 Boundaries
1. **NO Bundle Ranking or Scoring**: Phase 24 provides transparent requirement coverage ratios and risk inventories. It NEVER generates an opaque single "bundle score" or algorithm-specific ranking.
2. **NO Automated Joins or Data Engineering**: Phase 24 produces a **non-executing descriptive compatibility plan**. It NEVER executes joins, downloads raw files, transforms columns, or performs automated data engineering.
3. **Complementary Coverage $\neq$ Compatibility**: Having dataset A cover features and dataset B cover targets does NOT imply compatibility unless verified join keys and entity linkages are proven.
4. **Transparent Lineage**: Full traceability is maintained:
   $$\text{Problem (PROB-XXXX)} \to \text{DRS (DRS-XXXX)} \to \text{Candidates (CAND-XXXX)} \to \text{Verifications (VER-XXXX)} \to \text{Matches (MAT-XXXX)} \to \text{Bundle (BND-XXXX)}$$

---

## 2. Architecture & Data Flow

```mermaid
graph TD
    subgraph Upstream Lineage
        P[ProblemSpecification PROB-XXXX] --> D[DatasetRequirementSpecification DRS-XXXX]
        D --> C[Discovery Candidates CAND-XXXX]
        C --> V[DatasetVerificationRecord VER-XXXX]
        V --> M[DatasetMatchRecord MAT-XXXX]
    end

    subgraph Phase 24 Bundle Compatibility Engine
        M & V & D & P --> BE[DatasetBundleEngine]
        BE --> JK[JoinKeyAnalyzer]
        BE --> AA[AlignmentAnalyzer]
        BE --> GA[GovernanceCompatibilityAnalyzer]
        
        JK --> RG[Pairwise Relationship Graph]
        AA --> RG
        GA --> GC[Collective Governance Evaluation]
        
        RG & GC --> CR[Collective Requirement Coverage]
        CR --> BS[Deterministic Bundle Status Resolution]
        BS --> BP[Non-Executing Compatibility Plan]
    end

    subgraph Output & Storage
        BP --> BR[DatasetBundleRecord BND-XXXX]
        BR --> DB[(SQLite Registry data/registry.db)]
        BR --> API[Phase 24 REST APIs]
        BR --> UI[Frontend React Registry & Inspector]
    end
```

---

## 3. Canonical Data Models (`DatasetBundleRecord` v1.0)

Phase 24 introduces canonical, schema-versioned models (`1.0`) in [`src/ml/dataset_bundle/bundle_schema.py`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/src/ml/dataset_bundle/bundle_schema.py):

* **`DatasetBundleRecord`**: Root canonical artifact representing the multi-dataset bundle evaluation.
* **`BundleMember`**: Verified candidate dataset participating in the bundle with canonical role classification (`PRIMARY`, `SUPPLEMENTARY`, `REFERENCE`, `LABEL_SOURCE`, `FEATURE_SOURCE`, `LOOKUP_SOURCE`, `TEMPORAL_SOURCE`, `SPATIAL_SOURCE`, `UNKNOWN`).

---

## 4. Join Key Analysis & Classification

The [`JoinKeyAnalyzer`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/src/ml/dataset_bundle/join_key_analyzer.py) applies evidence-based classification rules:

| Match Type | Evidence Condition | Confidence | Join Risk |
| :--- | :--- | :--- | :--- |
| `EXACT_KEY_MATCH` | Identical column names matching established domain entity patterns (e.g. `customer_id`, `patient_id`, `vin`). | 0.95 | Minimal (unless type mismatch). |
| `DOCUMENTED_RELATIONSHIP` | Explicit foreign key references or relationship declarations found in verified documentation/metadata. | 0.90 | Low risk. |
| `SEMANTIC_KEY_MATCH` | Controlled synonym pairs (e.g. `client_id` $\leftrightarrow$ `customer_id`, `account_id` $\leftrightarrow$ `user_id`). | 0.80 | Medium risk (`SEMANTIC_KEY_UNCERTAIN`). |
| `POSSIBLE_KEY` | Generic identifier column (`id` $\leftrightarrow$ `id`) or unconfirmed shared attributes without foreign-key documentation. | 0.30–0.40 | High risk (`SEMANTIC_KEY_UNCERTAIN`, `UNVERIFIED_RELATIONSHIP`). |
| `NO_KEY` | Completely disjoint schemas with zero linkable identifier candidates. | 1.00 | Blocking linkage risk. |
| `UNKNOWN` | Unverified or absent schema evidence preventing conclusive join key analysis. | 0.00 | Insufficient evidence risk. |

---

## 5. Multi-Dimensional Compatibility Dimensions

Evaluated pairwise and collectively via [`AlignmentAnalyzer`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/src/ml/dataset_bundle/alignment_analyzer.py) and [`GovernanceCompatibilityAnalyzer`](file:///c:/Users/devap/Documents/Dataset%20Quality%20Score%20Predictor/src/ml/dataset_bundle/governance_compatibility_analyzer.py):

1. **Entity Granularity**: Validates whether candidates operate at the same observational unit (`CUSTOMER_LEVEL`, `TRANSACTION_LEVEL`, `PATIENT_LEVEL`, `GEOGRAPHIC_REGION_LEVEL`). Surfaces aggregation requirements for hierarchical pairings.
2. **Temporal Alignment**: Detects static vs time-series data, verifies timestamp overlap periods, and flags timezone conversion requirements.
3. **Spatial Alignment**: Validates geographic coordinate systems (e.g. `WGS84`, `NAD83`, `EPSG:4326`) and identifies required spatial reprojection steps.
4. **Schema Compatibility**: Detects identical column names with divergent types (`INTEGER` vs `CATEGORICAL`), surfacing semantic conflicts before join formulation.
5. **Cross-Source Duplication**: Identifies potential duplicate sources or mirrors via canonical dataset IDs, URLs, and shared candidate groupings.
6. **Governance & Licensing**: Analyzes license interactions (e.g. permissive `MIT`/`Apache-2.0` vs copyleft `GPL-3.0` vs non-commercial `CC-BY-NC-4.0`) against problem commercialization policies.

---

## 6. Deterministic Bundle Status Resolution Matrix

The bundle outcome is determined deterministically without arbitrary threshold scoring:

```mermaid
flowchart TD
    Start[Evaluate Bundle] --> CheckBlocking{Blocking Incompatibilities or Commercial License Conflicts?}
    CheckBlocking -- Yes --> Incompatible[BUNDLE_INCOMPATIBLE]
    CheckBlocking -- No --> CheckEvidence{Missing Join Key or Unknown Blocking Requirements?}
    CheckEvidence -- Yes --> Insufficient[BUNDLE_INSUFFICIENT_EVIDENCE]
    CheckEvidence -- No --> CheckAuth{Member Requires Credentials/Auth?}
    CheckAuth -- Yes --> Conditional[BUNDLE_CONDITIONAL]
    CheckAuth -- No --> CheckCoverage{Partial Feature Satisfaction or Non-Blocking Unknowns?}
    CheckCoverage -- Yes --> Partial[BUNDLE_PARTIALLY_COMPATIBLE]
    CheckCoverage -- No --> Compatible[BUNDLE_COMPATIBLE]
```

---

## 7. REST API Endpoints (Phase 24)

| HTTP Method | Route | Description |
| :--- | :--- | :--- |
| `POST` | `/api/dataset-bundles/evaluate` | Evaluates multi-dataset bundle compatibility. |
| `GET` | `/api/dataset-bundles` | Lists all evaluated dataset bundle records. |
| `GET` | `/api/dataset-bundles/{bundle_id}` | Retrieves full bundle record by ID. |
| `GET` | `/api/dataset-bundles/{bundle_id}/members` | Lists bundle members and role assignments. |
| `GET` | `/api/dataset-bundles/{bundle_id}/relationships` | Retrieves pairwise relationship graph and join keys. |
| `GET` | `/api/dataset-bundles/{bundle_id}/requirements` | Retrieves collective requirement coverage evaluation. |
| `GET` | `/api/dataset-bundles/{bundle_id}/plan` | Retrieves non-executing compatibility plan. |
| `GET` | `/api/dataset-bundles/{bundle_id}/conflicts` | Lists schema, duplication, and license conflicts. |
| `GET` | `/api/dataset-bundles/{bundle_id}/evidence` | Lists evidence links with verification traceability. |
| `POST` | `/api/dataset-bundles/{bundle_id}/refresh` | Creates an immutable new snapshot version. |

---

## 8. CLI Commands (Phase 24)

* `python main.py evaluate-dataset-bundle --problem-id PROB-001 --requirement-id DRS-001 --candidates CAND-001 CAND-002`
* `python main.py list-dataset-bundles [--problem-id PROB-001] [--json]`
* `python main.py show-dataset-bundle --bundle-id BND-XXXX`
* `python main.py show-bundle-members --bundle-id BND-XXXX`
* `python main.py show-bundle-relationships --bundle-id BND-XXXX`
* `python main.py show-bundle-conflicts --bundle-id BND-XXXX`
* `python main.py show-bundle-plan --bundle-id BND-XXXX`
* `python main.py refresh-dataset-bundle --bundle-id BND-XXXX`

---

## 9. Verification & Regression Results

### Dedicated Phase 24 Tests
```text
tests/test_dataset_bundle.py: 111 / 111 PASSED (100%)
```

### Phases 19–24 Regression Suite
```text
tests/test_problem_intelligence.py
tests/test_data_requirements.py
tests/test_dataset_discovery.py
tests/test_dataset_verification.py
tests/test_dataset_matching.py
tests/test_dataset_bundle.py
============================================================
470 / 470 PASSED (100%)
```

### Full Repository Regression Suite
```text
FULL_REPOSITORY_TESTS:
717 / 717 PASSED (100%)
```

### Frontend Build
```text
vite v8.2.0 building client environment for production...
✓ 2759 modules transformed.
✓ built in 1.32s
```

---

## 10. Architectural Handoff to Phase 25

Phase 24 output (`DatasetBundleRecord`) serves as the input foundation for **Phase 25: Algorithm & Model Recommendation Intelligence**:
* Upstream matches and bundles provide confirmed feature coverage, join safety, and data availability.
* Phase 25 consumes verified bundle compatibility without modifying bundle lineage or executing data joins.
