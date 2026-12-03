# Phase 16: Model Benchmarking & Selection Intelligence

## 1. Objective

Phase 16 establishes the **Model Benchmarking & Selection Intelligence** layer of DataInsight AI.
While Phase 12 traces dataset lineage, Phase 13 measures distributional dataset drift, Phase 14 evaluates model performance shifts, and Phase 15 stress-tests models under simulated perturbations, Phase 16 answers the central model selection question:

> **"Among the candidate ML algorithms evaluated under a unified cross-validation protocol, which model delivers the strongest empirical trade-off between predictive accuracy, cross-validation stability, empirical robustness, and evidence quality?"**

This system is an **empirical decision-support framework**, not a claim of causal optimality, not a production guarantee, and not an automated deployment pipeline.

```text
PHASE 12 ────────▶ PHASE 13 ────────▶ PHASE 14 ────────▶ PHASE 15 ────────▶ PHASE 16
Dataset             Dataset            Performance         Robustness         Model
Versioning          Drift Engine       Monitoring          Benchmark          Benchmarking &
("Which dataset?")  ("What changed?")  ("Performance?")   ("Stress test?")   Selection Intelligence
                                                                              ("Which candidate?")
```

---

## 2. Scientific Principles & Non-Causal Grounding

1. **Benchmark Contextuality $\neq$ Universal Superiority**:
   - The selected model is labeled the *"benchmark winner"* or *"best observed candidate"* under the specified cross-validation configuration.
   - Standard recommendation format: *"Best among the evaluated candidates under the selected benchmark configuration."*
   - Never claim future performance guarantees or universal algorithmic superiority.
2. **Strict Data Leakage Prevention**:
   - For every cross-validation fold, preprocessing (imputation, scaling, categorical encoding, target encoding) is fitted **strictly on the training fold** and transformed out-of-fold onto the validation fold.
   - The validation fold never informs training preprocessing.
3. **Cross-Validation Stability $\neq$ Robustness**:
   - Low variance across CV folds is defined as **Cross-Validation Stability**.
   - Resilience against simulated missingness, outliers, and distribution shifts is defined as **Empirical Robustness** (evaluated via Phase 15).
4. **Transparent, Multi-Attribute Scorecards**:
   - Performance scores are never buried behind unexplained composite metrics. Raw primary metrics, fold-level distributions, standard deviations, confidence intervals, and robustness scores remain fully visible.
   - Models performing within practical tolerance ($|\Delta| \le 0.005$) are explicitly classified as `STATISTICAL / PRACTICAL TIE` rather than forcing an artificial winner.
5. **Sample Size Safety Policies**:
   - Sample sizes below $N < 30$ observations automatically yield `INSUFFICIENT_EVIDENCE`.

---

## 3. Architecture

```text
src/
└── ml/
    └── benchmarking/
        ├── __init__.py                     # Package exports
        ├── benchmark_schema.py             # Enums, Pydantic schemas, thresholds, caveats
        ├── model_candidate_registry.py     # Multi-task candidate model registry
        ├── cv_engine.py                    # Leakage-free K-Fold / StratifiedKFold CV engine
        ├── benchmark_evaluator.py          # Metric aggregations, 95% CIs, and stability scoring
        ├── model_ranker.py                 # Direction-aware ranking, tie detection, and narratives
        ├── pareto_analyzer.py              # Performance vs Robustness Pareto frontier
        └── benchmark_runner.py             # End-to-end benchmark orchestrator

src/services/
└── model_benchmark_service.py              # Service layer & SQLite registry (data/registry.db)

tests/
└── test_model_benchmark.py                 # Comprehensive test suite covering categories A through W
```

---

## 4. Supported Task Families & Candidate Models

| Task Family | Supported Models | Primary Metric | Direction |
| :--- | :--- | :--- | :--- |
| **Regression** | Linear Regression, Ridge, Random Forest Regressor, Gradient Boosting Regressor, HistGradientBoostingRegressor | $R^2$ | HIGHER_IS_BETTER |
| **Binary Classification** | Logistic Regression, Random Forest Classifier, Gradient Boosting Classifier, HistGradientBoostingClassifier | $F1$ Score | HIGHER_IS_BETTER |
| **Multiclass Classification** | Logistic Regression, Random Forest Classifier, Gradient Boosting Classifier, HistGradientBoostingClassifier | Macro $F1$ | HIGHER_IS_BETTER |
| **Multilabel Classification** | Binary Relevance, MultiOutputClassifier, Classifier Chains | Micro $F1$ | HIGHER_IS_BETTER |

---

## 5. Leakage-Free Cross-Validation Protocol

```text
Raw Dataset Split into K Folds (Stratified for Classification, KFold for Regression/Multilabel)
                     │
                     ▼
             Fold k (1 ... K)
     ┌───────────────┴───────────────┐
     ▼                               ▼
Train Fold Split              Validation Fold Split
(80% of data)                 (20% of data)
     │                               │
Fit Encoders, Imputer, Scaler        │
strictly on Train Fold               │
     │                               │
Transform Train Fold ─────────▶ Transform Validation Fold
     │                          (using Train-fitted encoders/scaler)
Fit Candidate Model                  │
on Transformed Train                 │
     │                               │
     └─────────────────────────▶ Evaluate Model
                                 on Transformed Validation Fold
                                     │
                                     ▼
                            Record Fold k Metrics
```

---

## 6. Stability, Evidence Quality & Ranking Methodology

### Cross-Validation Stability
- Computed using the sample standard deviation of the primary metric across validation folds:
  - `HIGH_STABILITY`: $\text{CV Std} \le 0.03$
  - `MODERATE_STABILITY`: $0.03 < \text{CV Std} \le 0.08$
  - `LOW_STABILITY`: $\text{CV Std} > 0.08$

### Evidence Quality
- `STRONG_EVIDENCE`: $N \ge 100$, all $K$ folds succeeded, $\text{CV Std} \le 0.06$.
- `MODERATE_EVIDENCE`: $N \ge 30$, all folds succeeded.
- `LIMITED_EVIDENCE`: $N \ge 30$, but partial fold errors or $< 3$ folds.
- `INSUFFICIENT_EVIDENCE`: $N < 30$.

### Practical Tie Handling
- If $|\text{Metric}_A - \text{Metric}_B| \le 0.005$, candidate $B$ is tagged as `STATISTICAL / PRACTICAL TIE` with the benchmark winner.
- Tie-breaking hierarchy:
  1. Primary metric mean
  2. Cross-validation stability (lower CV standard deviation)
  3. Empirical robustness score (if evaluated)

---

## 7. Multi-Objective Pareto Frontier & Trade-Off Analysis

When Phase 15 robustness benchmarking is enabled, candidates are evaluated on two non-trivial empirical axes:
- **Axis 1 (X)**: Primary Predictive Performance (Cross-Validation Mean)
- **Axis 2 (Y)**: Empirical Robustness Score ($0\text{--}100$)

A model $A$ dominates $B$ if:
$$\text{Performance}_A \ge \text{Performance}_B \quad \text{and} \quad \text{Robustness}_A \ge \text{Robustness}_B$$
with strict inequality on at least one axis.

- **Pareto-Efficient Candidates**: Non-dominated models representing optimal performance-vs-robustness trade-offs.
- **Trade-Off Summaries**: Explicit pairwise explanations:
  > *"Model A provides higher observed R² (+0.0410), whereas Model B provides stronger stress resilience (+8.5 robustness points)."*

---

## 8. Database Persistence & Provenance Lineage

Tables in `data/registry.db`:
1. `model_benchmarks`:
   - `benchmark_id`: Sequential ID `MB-0001`, `MB-0002`...
   - `reference_version_id`, `evaluation_version_id`
   - `task_type`, `target`, `primary_metric`, `candidate_count`, `successful_candidates`
   - `recommended_model`, `benchmark_status`, `cv_folds`, `seed`, `created_at`, `benchmark_data`
2. `model_benchmark_results`:
   - `result_id`, `benchmark_id`, `model_name`, `model_family`
   - `primary_metric`, `mean_metric`, `std_metric`, `rank`, `recommendation_status`
   - `evidence_quality`, `robustness_score`, `worst_case_degradation`, `fit_duration_sec`, `result_data`
3. `model_benchmark_folds`:
   - `fold_id`, `benchmark_id`, `model_name`, `fold_number`, `train_sample_count`, `val_sample_count`, `metric_values`, `status`, `fold_data`
4. Provenance Lineage:
   - `dataset_version` $\xrightarrow{\text{MODEL\_BENCHMARKED\_ON}}$ `model_benchmark`
   - `model_benchmark` $\xrightarrow{\text{MODEL\_SELECTED\_FROM}}$ `model`

---

## 9. REST API Reference

- `POST /api/model-benchmarks`: Run multi-model cross-validation benchmark.
- `GET /api/model-benchmarks`: List historical benchmarks with optional filtering (`reference_version_id`, `task_type`, `status`).
- `GET /api/model-benchmarks/{benchmark_id}`: Retrieve complete benchmark report.
- `GET /api/model-benchmarks/{benchmark_id}/models`: Retrieve ranked candidate models.
- `GET /api/model-benchmarks/{benchmark_id}/models/{model_name}`: Retrieve fold breakdown and diagnostics for a model.
- `GET /api/model-benchmarks/candidates/{task_type}`: List available candidate models and metadata for a task family.

---

## 10. CLI Commands

- `benchmark-models`: Execute benchmark via CLI:
  ```powershell
  python main.py benchmark-models --reference DS-0001 --task regression --target quality_score --folds 5
  ```
- `list-model-benchmarks`: List historical benchmarks:
  ```powershell
  python main.py list-model-benchmarks
  ```
- `show-model-benchmark <id>`: Show scorecard and recommendations:
  ```powershell
  python main.py show-model-benchmark MB-0001
  ```
- `compare-models <id>`: Tabular comparison of candidate models:
  ```powershell
  python main.py compare-models MB-0001
  ```

---

## 11. Mandatory Scientific Caveats

1. Candidate rankings identify the best-performing candidate under the configured cross-validation protocol and dataset split. They do not constitute universal or causal optimality.
2. Cross-validation stability reflects metric consistency across held-out training folds and must not be confused with empirical robustness against external data perturbations.
3. Empirical robustness scores represent model resilience under simulated synthetic stress and do not guarantee immunity to real-world pipeline corruption.
4. Feature contributions extracted via explainability engines reflect associative model reliance, not causal domain relationships.
5. Sample sizes below 30 observations provide insufficient statistical power for reliable model selection.
