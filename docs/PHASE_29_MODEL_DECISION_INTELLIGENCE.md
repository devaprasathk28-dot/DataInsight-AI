# PHASE 29: EMPIRICAL EVIDENCE SYNTHESIS & MODEL DECISION INTELLIGENCE

## 1. Executive Summary & Foundational Invariants

Phase 29 introduces **Empirical Evidence Synthesis & Model Decision Intelligence** to the DataInsight AI platform. Building upon the verified layers of the machine learning decision pipeline:

```text
Phase 25: Algorithm Capability Registration
   ↓
Phase 26: Problem–Dataset–Algorithm Compatibility
   ↓
Phase 27: Evidence-Based Suitability & Decision Criteria Profiles
   ↓
Phase 28: Controlled Empirical Experimentation & Measurement
   ↓
Phase 29: Empirical Evidence Synthesis & Model Decision Intelligence
   ↓
Human Decision-Maker: Final Model Selection & Deployment Sign-Off
```

### Core Invariant & Mathematical Separation

$$\text{Capability (P25)} \neq \text{Compatibility (P26)} \neq \text{Suitability (P27)} \neq \text{Empirical Measurement (P28)} \neq \text{Decision Evidence Synthesis (P29)} \neq \text{Selection}$$

### Strict Prohibitions Enforced in Phase 29
1. **NO Automatic Ranking**: The system strictly forbids assigning rank numbers (`#1`, `#2`, `rank_1`), leaderboards, or relative rank positions.
2. **NO Winner Declarations**: The system NEVER declares a "Winner", "Best Algorithm", "Champion", or "Optimal Choice".
3. **NO Automatic Selection**: The system presents balanced, evidence-backed `DecisionAlternative` records with empirical strengths, empirical limitations, and unmeasured evidence gaps for human decision-maker review.
4. **NO Metric Collapse**: Performance metrics (Accuracy, ROC-AUC, F1, RMSE) and resource dimensions (Training Time, Latency, Memory) remain strictly distinct and are never collapsed into a single composite or weighted total score.
5. **NO Silent Imputation**: Missing empirical measurements or uncertainty intervals remain explicitly `UNKNOWN`.
6. **NO Averaging Contradictions**: Experiments with conflicting outcomes under identical protocols are classified as `CONFLICTING` rather than silently averaged.

---

## 2. Mathematical & Formal Architecture

### 2.1 Experiment Eligibility Audit (11 Mandatory Dimensions)

Every candidate Phase 28 experiment must undergo an automated 11-dimension eligibility verification before entering decision synthesis:

1. $\text{Experiment Completeness}$: Experiment status must be `COMPLETED` or `PARTIALLY_COMPLETED`.
2. $\text{Protocol Validity}$: Presence of valid `ExperimentProtocol` definition.
3. $\text{Leakage Status}$: Verification of zero confirmed data leakage (`NO_LEAKAGE`). Confirmed leakage (`TARGET_LEAKAGE`, `TEMPORAL_LEAKAGE`, `GROUP_LEAKAGE`) immediately blocks synthesis.
4. $\text{Metric Applicability}$: Availability of measured metric summaries.
5. $\text{Dataset Version Match}$: Explicit match of `dataset_id` and `dataset_version`.
6. $\text{Problem Match}$: Explicit match of upstream `problem_id`.
7. $\text{Target Match}$: Explicit match of target column definition.
8. $\text{Feature Policy Match}$: Consistency of feature inclusion/exclusion policies.
9. $\text{Split Strategy Validity}$: Verification of non-invalid cross-validation split configuration.
10. $\text{Reproducibility Status}$: Presence of immutable Phase 28 SHA-256 snapshot.
11. $\text{Failure Status}$: Traceability of fold-level execution failure events.

### 2.2 Pairwise Experiment Comparability (11 Dimensions)

Two experiments $E_1$ and $E_2$ are classified across:
- `DIRECTLY_COMPARABLE`: Identical dataset version, dataset hash, problem, target, split strategy, fold count, and overlapping metric definitions.
- `CONDITIONALLY_COMPARABLE`: Minor configuration variations (e.g. fold count variation or split difference with documented caveats).
- `NOT_COMPARABLE`: Dataset version mismatch, target definition mismatch, or disjoint metric spaces.

### 2.3 Multi-Objective Pareto Non-Dominance Frontier

For candidate algorithms $\mathcal{A} = \{A_1, \dots, A_k\}$ evaluated across $D$ objectives (e.g. maximizing Macro F1, minimizing Training Time, minimizing Inference Latency):

An algorithm $A_i$ **dominates** $A_j$ ($A_i \succ A_j$) if and only if:
$$\forall d \in \{1, \dots, D\}, \quad \text{score}(A_i, d) \ge \text{score}(A_j, d) \quad \land \quad \exists d \in \{1, \dots, D\}, \quad \text{score}(A_i, d) > \text{score}(A_j, d)$$

Algorithms with no dominating candidate in $\mathcal{A}$ form the **Pareto Non-Dominance Frontier** (`PARETO_EFFICIENT`). Pareto efficiency is presented as a mathematical relationship, accompanied by explicit disclaimers that non-dominance does not constitute a superiority claim.

---

## 3. Relational Persistence Schema (15 SQLite Tables)

Phase 29 implements complete relational persistence in SQLite:

1. `decision_analyses`: Top-level analysis records, dataset versions, profile IDs, analysis status (`COMPLETED`, `CONFLICTING`, `INSUFFICIENT_EVIDENCE`), timestamps.
2. `decision_analysis_inputs`: Linkage to evaluated Phase 28 experiment IDs.
3. `decision_eligibility`: 11-dimension eligibility audit results and failure flags.
4. `experiment_comparability`: Pairwise comparability records and dimension compatibility.
5. `performance_summaries`: Aggregated fold statistics (mean, median, std, min, max, fold dispersion, n_folds).
6. `metric_comparisons`: Metric metadata and optimization directions (`HIGHER_IS_BETTER`, `LOWER_IS_BETTER`).
7. `uncertainty_summaries`: 95% bootstrap confidence intervals, fold ranges, uncertainty methods.
8. `resource_summaries`: Measured wall time, CPU time, peak memory, and inference latency.
9. `failure_summaries`: Total runs attempted, failed runs, invalid runs, failure rates, failure categories.
10. `robustness_summaries`: Stability scores across fold dispersion and perturbation.
11. `criterion_evaluations`: Empirical evaluation of Phase 27 criteria (`SATISFIED`, `NOT_SATISFIED`, `UNKNOWN`).
12. `decision_tradeoffs`: Pairwise multi-criteria trade-off identification.
13. `decision_alternatives`: Balanced candidate alternatives with verified strengths, limitations, and gaps.
14. `pareto_analyses`: Pareto efficient, dominated, and unclassified algorithm classifications.
15. `decision_snapshots`: Deterministic SHA-256 reproducibility hashes.

---

## 4. REST API Endpoints (15 Canonical Endpoints)

| # | HTTP Method & Path | Description |
|---|---|---|
| 1 | `GET /api/decision-analyses` | List all historical empirical decision analyses. |
| 2 | `POST /api/decision-analyses/create` | Synthesize Phase 28 experiments into a complete decision analysis record. |
| 3 | `POST /api/decision-analyses/validate` | Validate experiment eligibility and pairwise comparability without saving. |
| 4 | `GET /api/decision-analyses/{analysis_id}` | Retrieve complete decision analysis record. |
| 5 | `GET /api/decision-analyses/{analysis_id}/status` | Retrieve decision analysis lifecycle status. |
| 6 | `GET /api/decision-analyses/{analysis_id}/alternatives` | Retrieve evidence-backed decision alternatives for human review. |
| 7 | `GET /api/decision-analyses/{analysis_id}/eligibility` | Retrieve 11-dimension eligibility assessments for all input experiments. |
| 8 | `GET /api/decision-analyses/{analysis_id}/comparability` | Retrieve pairwise experimental comparability records. |
| 9 | `GET /api/decision-analyses/{analysis_id}/performance` | Retrieve synthesized empirical performance metrics. |
| 10 | `GET /api/decision-analyses/{analysis_id}/uncertainty` | Retrieve synthesized empirical uncertainty intervals and fold ranges. |
| 11 | `GET /api/decision-analyses/{analysis_id}/resources` | Retrieve synthesized computational resource measurements. |
| 12 | `GET /api/decision-analyses/{analysis_id}/failures` | Retrieve execution failure telemetry and failure rates. |
| 13 | `GET /api/decision-analyses/{analysis_id}/criteria` | Retrieve empirical evaluation outcomes against Phase 27 criteria. |
| 14 | `GET /api/decision-analyses/{analysis_id}/tradeoffs` | Retrieve identified multi-criteria trade-offs. |
| 15 | `GET /api/decision-analyses/{analysis_id}/snapshot` | Retrieve deterministic SHA-256 reproducibility snapshot. |

---

## 5. CLI Command Interface (12 Canonical Commands)

| Command | Arguments | Description |
|---|---|---|
| `decision-validate` | `--experiments <E1,E2> [--dataset-version <V>]` | Validate experiment eligibility & comparability. |
| `decision-create` | `--problem <P> --dataset <D> --experiments <E1,E2>` | Synthesize experiments into a new decision analysis. |
| `decision-list` | `[--json]` | List all recorded decision analyses. |
| `decision-show` | `<analysis_id> [--json]` | Display formatted analysis overview. |
| `decision-status` | `<analysis_id> [--json]` | Display lifecycle status and unresolved questions. |
| `decision-eligibility` | `<analysis_id> [--json]` | Display 11-dimension eligibility audit results. |
| `decision-comparability` | `<analysis_id> [--json]` | Display pairwise comparability records. |
| `decision-performance` | `<analysis_id> [--json]` | Display synthesized performance metrics. |
| `decision-uncertainty` | `<analysis_id> [--json]` | Display 95% bootstrap confidence intervals. |
| `decision-resources` | `<analysis_id> [--json]` | Display measured computational resources. |
| `decision-tradeoffs` | `<analysis_id> [--json]` | Display identified multi-criteria trade-offs. |
| `decision-alternatives` | `<analysis_id> [--json]` | Display decision alternatives with strengths and gaps. |

---

## 6. Frontend UI: Phase 29 Workspace

The DataInsight AI frontend includes a dedicated **Phase 29: Decision Intelligence Workspace** tab featuring:
- **Synthesis Overview Banner**: High-level telemetry, analysis status, evaluated candidate algorithm count, and comparison metric count.
- **Candidate Decision Alternatives Matrix**: Balanced cards displaying empirical strengths, limitations, unmeasured evidence gaps, criteria alignment, and Pareto efficiency badges.
- **Multi-Criteria Trade-Off Visualizer**: Pairwise interactive trade-off comparisons contrasting performance gains against computational resource costs.
- **Pareto Frontier Explorer**: Multi-objective non-dominance classification breakdown.
- **Experimental Eligibility & Comparability Inspection Modal**: Deep modal audit verifying all 11 eligibility dimensions and pairwise compatibility matrices.
