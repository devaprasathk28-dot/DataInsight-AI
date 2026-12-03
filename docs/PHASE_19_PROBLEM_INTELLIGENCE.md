# PHASE 19 — PROBLEM INTELLIGENCE ENGINE

## 1. Objective

Phase 19 initiates the new **Problem-First Data Intelligence** paradigm within the DataInsight AI platform. Rather than requiring users to understand machine learning algorithms, dataset schemas, or mathematical paradigms, Phase 19 allows practitioners and business stakeholders to describe real-world challenges in plain English:

```text
User Problem (Natural Language)
              ↓
  Phase 19: Problem Intelligence Engine
              ↓
  Structured Machine-Readable ML Problem Specification
              ↓
  Phase 20: Data Requirement Intelligence
              ↓
  Phase 21: Dataset Discovery
```

The engine formulates unstructured text into a canonical, versioned, machine-readable `ProblemSpecification` contract while explicitly preserving ambiguities, missing fields, evidence spans, and confidence levels.

### Strict Scientific Boundaries
Phase 19 adheres to firm operational principles:
- **No dataset search, downloading, or ranking** (deferred to Phase 21).
- **No automatic algorithm selection or training** (problem understanding only).
- **No hallucinated assumptions**: unspecified parameters strictly remain `UNKNOWN`.
- **Probabilistic explainability**: every major inference is bound to the exact source text span with rationale.

---

## 2. Architecture & Modules

The Problem Intelligence Engine is housed under `src/ml/problem_intelligence/` and exposed via `ProblemIntelligenceService`:

```text
src/
├── ml/
│   └── problem_intelligence/
│       ├── __init__.py
│       ├── problem_schema.py             # Enums, Pydantic data models, scientific caveats
│       ├── domain_analyzer.py            # 20+ domain keyword taxonomy & disambiguation
│       ├── paradigm_detector.py          # Supervised, Unsupervised, Semi, RL, Self-supervised
│       ├── task_type_detector.py         # Binary, Multiclass, Multilabel, Regression, TS, etc.
│       ├── concept_extractor.py          # Targets, input features, entities, modalities
│       ├── temporal_spatial_analyzer.py  # Forecasting horizons, windows, spatial scopes
│       ├── constraint_risk_analyzer.py   # Latency, edge, privacy, criteria, risk levels
│       ├── ambiguity_clarification_engine.py # Ambiguity detection & prioritized questions
│       └── problem_formulator.py         # Orchestrator & iterative refinement workflow
├── services/
│   └── problem_intelligence_service.py   # SQLite persistence & registry (data/registry.db)
```

---

## 3. Problem Specification Schema

The canonical `ProblemSpecification` contract is versioned (`schema_version = "1.0"`):

| Field | Type | Description |
|---|---|---|
| `schema_version` | `str` | `"1.0"` canonical contract version for Phase 20 consumption |
| `problem_id` | `str` | Sequential deterministic identifier (e.g. `PI-0001`) |
| `created_at` | `str` | ISO 8601 UTC timestamp |
| `original_user_prompt` | `str` | Exact sanitized input prompt |
| `domain` | `str` | Inferred business or scientific domain |
| `subdomain` | `Optional[str]` | Granular subdomain (e.g. `Customer Churn`, `Fraud Detection`) |
| `objective` | `str` | High-level non-hallucinatory goal statement |
| `problem_statement` | `str` | Concise, structured problem formulation |
| `ml_paradigm` | `str` | Recognized machine learning paradigm enum |
| `task_type` | `str` | Recognized specific ML task type enum |
| `target_concept` | `Optional[str]` | Candidate target concept (or `None` for Unsupervised/RL) |
| `target_status` | `str` | `TARGET_EXPLICIT`, `TARGET_INFERRED`, `TARGET_NOT_APPLICABLE`, `TARGET_UNKNOWN` |
| `target_type` | `str` | `BINARY`, `CONTINUOUS`, `CATEGORICAL`, `MULTILABEL`, `TIME_SERIES`, etc. |
| `input_concepts` | `List[InputConcept]` | Candidate features with source spans and confidence |
| `entity_concepts` | `List[EntityConcept]`| Primary modeled entity (e.g. `Customer`, `Transaction`, `Patient`) |
| `temporal_requirements` | `TemporalRequirement`| Horizons, lookback windows, frequencies, ordering |
| `spatial_requirements` | `SpatialRequirement` | Geographic scope (`CITY`, `DISTRICT`, `STATE`, `GPS`) |
| `data_modality` | `str` | `TABULAR`, `TIME_SERIES`, `TEXT`, `IMAGE`, `RL_TRANSITION_DATA` |
| `label_requirements` | `str` | `REQUIRED`, `NOT_REQUIRED`, `PARTIAL`, `NOT_APPLICABLE` |
| `label_availability` | `str` | `LABELED_AVAILABLE`, `PARTIALLY_LABELED`, `UNLABELED`, `UNKNOWN` |
| `constraints` | `List[ConstraintItem]` | Latency, edge deployment, privacy, licensing |
| `success_criteria` | `List[SuccessCriterion]` | Metrics, direction (`MAXIMIZE`, `MINIMIZE`), thresholds |
| `ambiguities` | `List[str]` | Ambiguities detected requiring disambiguation |
| `unknowns` | `List[str]` | Missing operational variables |
| `clarification_questions` | `List[ClarificationQuestion]` | Prioritized questions with suggested options |
| `field_confidence` | `Dict[str, FieldConfidence]` | Granular confidence scores & evidence levels per field |
| `evidence_spans` | `List[EvidenceSpan]` | Substrings in user prompt supporting inferences |
| `overall_confidence` | `float` | Weighted composite confidence score ($0.0 \dots 1.0$) |
| `interpretation_status` | `str` | `COMPLETE`, `PARTIALLY_SPECIFIED`, `AMBIGUOUS`, `INSUFFICIENT_INFORMATION` |
| `refinement_history` | `List[RefinementStep]` | Audit trail of iterative user refinements |

---

## 4. Supported Learning Paradigms & Task Types

### A. Paradigms
- `SUPERVISED_LEARNING`: Predict or classify known target variables given input features.
- `UNSUPERVISED_LEARNING`: Unlabeled clustering, grouping, anomaly detection, dimensionality reduction.
- `SEMI_SUPERVISED_LEARNING`: Partially labeled datasets, small labeled corpus with large unlabeled data.
- `REINFORCEMENT_LEARNING`: Agent, environment, state transitions, actions, rewards, control policies.
- `SELF_SUPERVISED_LEARNING`: Contrastive pretraining, masked language/image prediction without human labels.
- `UNKNOWN`: Insufficient evidence or conflicting statements.

### B. Task Types
- **Supervised**: `BINARY_CLASSIFICATION`, `MULTICLASS_CLASSIFICATION`, `MULTILABEL_CLASSIFICATION`, `REGRESSION`, `TIME_SERIES_FORECASTING`, `RANKING`, `SURVIVAL_ANALYSIS`, `SEQUENCE_PREDICTION`.
- **Unsupervised**: `CLUSTERING`, `DIMENSIONALITY_REDUCTION`, `ANOMALY_DETECTION`, `ASSOCIATION_ANALYSIS`, `REPRESENTATION_LEARNING`.
- **Semi-Supervised**: `SEMI_SUPERVISED_CLASSIFICATION`, `SEMI_SUPERVISED_REGRESSION`, `LABEL_PROPAGATION`, `PSEUDO_LABELING`.
- **Reinforcement**: `CONTROL`, `SEQUENTIAL_DECISION_MAKING`, `POLICY_LEARNING`, `OFFLINE_REINFORCEMENT_LEARNING`, `ONLINE_REINFORCEMENT_LEARNING`.
- **Self-Supervised**: `CONTRASTIVE_LEARNING`, `MASKED_PREDICTION`.

---

## 5. Domain Intelligence

Supports 20+ real-world domains with subdomain mapping:
Finance, Healthcare, Education, Retail, Manufacturing, Transportation, Energy, Agriculture, Telecommunications, Cybersecurity, Climate, Environment, Marketing, E-commerce, Supply Chain, Sports, Social Media, Government, Real Estate, Industrial IoT, General / Unknown, OTHER_DOMAIN.

---

## 6. Ambiguity & Clarification Engine

When users express underspecified or ambiguous goals, the system flags them:
- **Ambiguity Example**: `"I want to predict customer behavior."`
  - Inferred Status: `AMBIGUOUS`
  - Ambiguity Reason: Target behavior is unspecified (could be churn, purchase, lifetime value, or engagement).
  - Clarification Question: *"Which specific customer behavior do you want to model?"*
- **Vague Example**: `"I want to build an AI system."`
  - Inferred Status: `INSUFFICIENT_INFORMATION`
  - Clarification Question: *"What specific outcome or decision should the AI system predict or optimize?"*

---

## 7. Iterative Refinement Workflow

Users can iteratively refine specifications without starting from scratch:
```text
User provides additional input: "Data covers 24 months, fully labeled, and we want to maximize recall."
                  ↓
ProblemFormulator.refine(spec, refinement_text)
                  ↓
Re-evaluates specification with combined context
                  ↓
Tracks updated_fields: ['historical_window', 'label_availability', 'success_criteria']
                  ↓
Records step in refinement_history audit trail
```

---

## 8. Database Architecture

Persisted in `data/registry.db` via table `problem_specifications`:

```sql
CREATE TABLE IF NOT EXISTS problem_specifications (
    problem_id TEXT PRIMARY KEY,
    schema_version TEXT NOT NULL,
    original_user_prompt TEXT NOT NULL,
    domain TEXT NOT NULL,
    subdomain TEXT,
    objective TEXT NOT NULL,
    problem_statement TEXT NOT NULL,
    ml_paradigm TEXT NOT NULL,
    task_type TEXT NOT NULL,
    target_concept TEXT,
    target_status TEXT NOT NULL,
    target_type TEXT NOT NULL,
    output_description TEXT,
    data_modality TEXT NOT NULL,
    label_requirements TEXT NOT NULL,
    label_availability TEXT NOT NULL,
    expected_prediction_horizon TEXT,
    granularity TEXT,
    deployment_context TEXT NOT NULL,
    risk_sensitivity INTEGER NOT NULL,
    risk_context TEXT NOT NULL,
    overall_confidence REAL NOT NULL,
    interpretation_status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    specification_json TEXT NOT NULL
);
```

---

## 9. REST API Endpoints

Under `/api/problem-intelligence`:

- `POST /api/problem-intelligence/analyze`: Formulates natural language into `ProblemSpecification`.
- `GET /api/problem-intelligence`: Lists historical specifications summary.
- `GET /api/problem-intelligence/{problem_id}`: Retrieves complete specification.
- `POST /api/problem-intelligence/{problem_id}/refine`: Refines existing specification.
- `GET /api/problem-intelligence/{problem_id}/evidence`: Returns field confidences and evidence spans.
- `GET /api/problem-intelligence/{problem_id}/questions`: Returns clarification questions.

---

## 10. CLI Commands

Integrated into `main.py`:

```bash
# Analyze a problem
python main.py problem-intelligence --prompt "I want to predict customer churn based on billing history."

# List registered problems
python main.py list-problems

# Inspect full specification
python main.py show-problem PI-0001

# Refine an existing specification
python main.py refine-problem PI-0001 --refinement "Data covers 24 months and is fully labeled."
```

---

## 11. Phase 20 Integration Contract

Phase 20 (Data Requirement Intelligence) consumes the exact `ProblemSpecification` produced in Phase 19:
- `problem_id`
- `schema_version`
- `ml_paradigm`
- `task_type`
- `target_concept`
- `target_type`
- `input_concepts`
- `entity_concepts`
- `temporal_requirements`
- `spatial_requirements`
- `data_modality`
- `label_requirements`
- `label_availability`
- `expected_prediction_horizon`
- `constraints`
- `unknowns`
- `ambiguities`
- `overall_confidence`

---

---

## 12. Modality vs. Temporal Semantics (Phase 19 Semantic Contract)

A critical architectural principle enforced in Phase 19 is the **strict decoupling of Temporal Requirements from Data Modality**:

```text
Temporal Requirement ≠ Data Modality
```

1. **Independent Representation**:
   - A dataset can contain historical or aggregated features (e.g., `previous_usage`, `billing_history`, `last_30_days_logins`) while remaining strictly a **`TABULAR`** dataset.
   - A prediction horizon (e.g., `"within 30 days"`, `"next quarter"`) defines a temporal prediction boundary, **not** a time-series sequential data modality.
2. **Strict Time Series Threshold**:
   - `TIME_SERIES` data modality is reserved strictly for explicit sequence and temporal-stream phrasing (e.g., `"time-series"`, `"sensor stream"`, `"every 15 minutes"`, `"timestamped observations over time"`).
   - Terms like `"usage history"`, `"historical data"`, or `"billing history"` default to **`TABULAR`** (or `UNKNOWN` if ambiguous).
3. **Temporal Metadata Isolation**:
   - Temporal attributes are tracked independently in `temporal_requirements`:
     - `has_temporal_component: bool`
     - `temporal_type: str`
     - `forecast_horizon: Optional[str]`
     - `historical_window: Optional[str]`
     - `sampling_frequency: Optional[str]`
     - `timestamp_requirement: bool`
     - `time_order_required: bool`

### Primary Verification Example

- **User Input**: `"I want to predict whether customers will leave within 30 days using their usage history."`
- **Output Specification**:
  - `ml_paradigm`: `SUPERVISED_LEARNING`
  - `task_type`: `BINARY_CLASSIFICATION`
  - `data_modality`: `TABULAR` *(Decoupled from temporal horizon)*
  - `temporal_requirements.has_temporal_component`: `true`
  - `temporal_requirements.forecast_horizon`: `"within 30 days"`
  - `interpretation_status`: `COMPLETE`

---

## 13. Scientific Limitations

1. Natural-language problem interpretation is probabilistic and dependent on input clarity.
2. Domain classification does not establish regulatory suitability or real-world safety.
3. Target inference is descriptive and reflects stated intent rather than dataset availability.
4. Confidence scores represent heuristic model certainty, not mathematical probability guarantees. Critical individual fields with weak or unknown confidence should be inspected directly rather than masked by high aggregate confidence.
5. Evidence spans attribute inference rationale but cannot verify unstated real-world intentions.
6. Problem formulation is structurally distinct from dataset validation, discovery, or algorithm selection.
7. Identified constraints reflect user claims and require empirical testing in downstream phases.

