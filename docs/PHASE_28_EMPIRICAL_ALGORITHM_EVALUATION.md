# Phase 28: Empirical Algorithm Evaluation & Experiment Intelligence

## 1. Executive Summary & Foundational Invariants

Phase 28 establishes DataInsight AI's empirical measurement framework, answering:
> **"How do these candidate algorithms actually perform on this specific dataset/problem under a controlled experimental protocol?"**

### The Invariant Separation Hierarchy

$$\text{Capability (P25)} \neq \text{Compatibility (P26)} \neq \text{Suitability (P27)} \neq \text{Empirical Performance (P28)} \neq \text{Selection}$$

- **Phase 25 (Capability)**: What algorithm families exist and what are their mathematical requirements?
- **Phase 26 (Compatibility)**: Can this algorithm execute on this dataset schema without error?
- **Phase 27 (Suitability)**: Which algorithms have justifiable evidence-based suitability against decision criteria?
- **Phase 28 (Empirical Evaluation)**: What are the exact measured performance metrics, uncertainty intervals, execution resources, and paired statistical differences under an isolated split protocol?
- **Prohibitions**: Strictly **NO** automatic ranking, leaderboards, "#1", "Winner", "Best Algorithm", automatic recommendation, or automatic selection.

---

## 2. Core Architecture

The `src/ml/algorithm_evaluation/` module contains:

1. **`evaluation_enums.py`**:
   - `ExperimentStatus`: `PLANNED`, `VALIDATING`, `READY`, `RUNNING`, `COMPLETED`, `PARTIALLY_COMPLETED`, `FAILED`, `INVALID`, `CANCELLED`, `SUPERSEDED`.
   - `SplitStrategy`: `KFOLD`, `STRATIFIED_KFOLD`, `TIME_SERIES_SPLIT`, `GROUP_KFOLD`, `REPEATED_KFOLD`, `TRAIN_VAL_TEST_HOLD_OUT`, `ROLLING_WINDOW`, `PURGED_GROUP_TIME_SPLIT`.
   - `EvaluationTaskType`: `BINARY_CLASSIFICATION`, `MULTICLASS_CLASSIFICATION`, `MULTILABEL_CLASSIFICATION`, `REGRESSION`, `TIME_SERIES_REGRESSION`, `CLUSTERING`, `ANOMALY_DETECTION`, `SURVIVAL_ANALYSIS`, `RANKING`.
   - `EvaluationMetric`: `ACCURACY`, `BALANCED_ACCURACY`, `F1_SCORE`, `F1_MACRO`, `F1_MICRO`, `F1_WEIGHTED`, `PRECISION`, `RECALL`, `ROC_AUC`, `PR_AUC`, `LOG_LOSS`, `BRIER_SCORE`, `MATTHEWS_CORRCOEF`, `MSE`, `RMSE`, `MAE`, `MEDIAN_AE`, `MAPE`, `R2_SCORE`, `EXPLAINED_VARIANCE`, `MAX_ERROR`, `SILHOUETTE_SCORE`, `CALINSKI_HARABASZ`, `DAVIES_BOULDIN`.
   - `MetricDirection`: `MAXIMIZE`, `MINIMIZE`, `NEUTRAL`.
   - `UncertaintyMethod`: `BOOTSTRAP_CI`, `FOLD_VARIABILITY`, `JACKKNIFE`, `CONFORMAL_INTERVAL`, `NONE`.
   - `EvaluationFailureCategory`: `PREPROCESSING_FAILURE`, `FIT_TIMEOUT`, `OOM_FAILURE`, `CONVERGENCE_FAILURE`, `NUMERICAL_INSTABILITY`, `PREDICTION_FAILURE`, `METRIC_COMPUTATION_FAILURE`, `DATA_LEAKAGE_DETECTED`, `RESOURCE_EXHAUSTED`, `UNKNOWN_FAILURE`.
   - `DataLeakageType`: `TARGET_LEAKAGE`, `TEMPORAL_LEAKAGE`, `GROUP_LEAKAGE`, `FEATURE_ENGINEERING_LEAKAGE`, `IMPUTATION_LEAKAGE`, `SCALING_LEAKAGE`, `ENCODING_LEAKAGE`, `NONE`.

2. **`evaluation_schemas.py`**:
   - `ExperimentProtocol`: Immutable protocol configuration with target, task type, split config, preprocessing config, metrics, seeds, hardware/budget limits.
   - `FoldResult`: Per-fold train/val scores, elapsed execution time, fold index, and sample counts.
   - `RunResult`: Aggregated metrics across folds, uncertainty estimates (Bootstrap 95% CI, fold std/median/IQR), and resource telemetry.
   - `StatisticalComparisonResult`: Paired fold difference tests (`PAIRED_T_TEST`, `WILCOXON_SIGNED_RANK`, `BOOTSTRAP_PAIRED_DIFFERENCE`), p-values, 95% CI of differences, effect sizes (Cohen's d).
   - `AlgorithmExperimentRecord`: Top-level experiment record with SHA-256 snapshot hashes and execution audit trail.

3. **`split_engine.py`**:
   - Deterministic cross-validation generation with rigorous split feasibility checks:
     - Rejects `STRATIFIED_KFOLD` for continuous regression tasks.
     - Validates that minority class sample count $\ge$ `n_splits`.
     - Strictly enforces temporal ordering in `TIME_SERIES_SPLIT`.
     - Validates zero group overlap in `GROUP_KFOLD`.

4. **`metrics_engine.py`**:
   - Task-aware metric computation dispatching with full multiclass/multilabel/regression support and metric direction awareness.

5. **`uncertainty_engine.py`**:
   - Non-parametric bootstrap confidence intervals (e.g. 1000 resamples), fold-level variability statistics (mean, std, median, min, max, IQR), and paired difference distributions.

6. **`resource_engine.py`**:
   - CPU user/system time, wall-clock time, RAM/GPU peak tracking, telemetry platform awareness.

7. **`failure_engine.py`**:
   - Traceback capture, classification into 10 structured failure categories, and experiment safety containment.

8. **`eligibility_engine.py`**:
   - Pre-experiment gatekeeper: blocks any candidate algorithm marked `INCOMPATIBLE` by Phase 26 or lacking minimum dataset prerequisites.

9. **`experiment_runner.py`**:
   - Deterministic fold loop execution. Preprocessing transformers (imputation, scaling, one-hot encoding) are fitted *strictly* on training folds, eliminating data leakage.
   - Computes deterministic SHA-256 snapshot hash of all inputs and results.

10. **`comparison_engine.py`**:
    - Generates descriptive paired comparisons across candidate runs without ranking. Computes paired t-test, Wilcoxon signed-rank test, and bootstrap difference intervals.

11. **`experiment_store.py`**:
    - SQLite persistence across 15 relational tables with full JSON serialization and indexing.

---

## 3. REST API Specification

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/algorithm-experiments/protocols` | `POST` | Create a new experiment protocol |
| `/api/algorithm-experiments/protocols` | `GET` | List all experiment protocols |
| `/api/algorithm-experiments/protocols/{id}` | `GET` | Get protocol details |
| `/api/algorithm-experiments/eligibility-check` | `POST` | Validate candidate eligibility via P26/P27 rules |
| `/api/algorithm-experiments/execute` | `POST` | Run evaluation for algorithm on dataset protocol |
| `/api/algorithm-experiments/runs` | `GET` | List all experiment run records |
| `/api/algorithm-experiments/runs/{id}` | `GET` | Get full run record with folds & uncertainty |
| `/api/algorithm-experiments/runs/{id}/folds` | `GET` | Get individual fold results |
| `/api/algorithm-experiments/compare` | `POST` | Statistical paired comparison between runs |
| `/api/algorithm-experiments/evidence/{id}` | `GET` | Get empirical evidence artifact for a run |
| `/api/algorithm-experiments/snapshot/{id}` | `GET` | Export tamper-evident SHA-256 snapshot |
| `/api/algorithm-experiments/cancel/{id}` | `POST` | Cancel a running/planned experiment |
| `/api/algorithm-experiments/metrics/catalog` | `GET` | Get catalog of supported task metrics |
| `/api/algorithm-experiments/summary` | `GET` | Global aggregate statistics of runs |
| `/api/algorithm-experiments/clear` | `DELETE` | Reset/clear experiment registry |

---

## 4. CLI Commands

| Command | Description |
| :--- | :--- |
| `experiment-protocol-create` | Create an evaluation protocol |
| `experiment-protocols-list` | List configured experiment protocols |
| `experiment-protocol-get` | View a specific protocol |
| `experiment-eligibility-check` | Check candidate compatibility/eligibility |
| `experiment-run` | Execute empirical evaluation run |
| `experiment-runs-list` | List all executed algorithm runs |
| `experiment-run-get` | View detailed run metrics and fold details |
| `experiment-run-folds` | List individual fold results for a run |
| `experiment-compare` | Compute paired statistical comparison |
| `experiment-evidence-get` | Export empirical evidence record |
| `experiment-snapshot` | Export deterministic SHA-256 snapshot |
| `experiment-metrics-catalog` | Display supported evaluation metrics |

---

## 5. UI Integration

- Added **"Empirical Experiments"** tab in the main navigation.
- Protocol Creator & Candidate Selector.
- Pre-experiment Eligibility Verification indicator.
- Multi-metric Execution Progress with fold-level breakdown cards.
- Paired Statistical Significance Matrix (P-values, effect sizes, Bootstrap 95% CIs).
- Evidence & Tamper-Evident SHA-256 Snapshot Inspector modal.
