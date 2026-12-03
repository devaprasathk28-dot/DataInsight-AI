# Phase 15: Model Robustness & Resilience Benchmark

## 1. Objective

Phase 15 introduces a controlled, reproducible **Model Robustness & Resilience Benchmark** for DataInsight AI. While Phase 13 measures *distributional dataset drift* and Phase 14 measures *empirical model performance changes* across natural dataset transitions, Phase 15 answers:

> **"How does model performance degrade when the evaluation dataset is deliberately subjected to controlled, reproducible stress perturbations?"**

This benchmark is an **empirical stress-test framework**, not a claim of causal robustness and not an automated retraining system.

```text
                    ┌─────────────────────────┐
                    │ Dataset Versioning (P12)│
                    └────────────┬────────────┘
                                 │
             ┌───────────────────┼───────────────────┐
             ▼                   ▼                   ▼
      ┌───────────────┐   ┌──────────────┐    ┌──────────────┐
      │  Drift Engine │   │ Performance  │    │  Robustness  │
      │  (Phase 13)   │─▶ │ Monitor (P14)│    │ Benchmark    │
      └───────────────┘   └──────────────┘    │ (Phase 15)   │
                                              └──────┬───────┘
                                                     │
                             ┌───────────────────────┼───────────────────────┐
                             ▼                       ▼                       ▼
                     Missingness Stress         Noise Stress         Distribution Stress
                     (0% - 50% MCAR)         (0.0 - 1.0 sigma)        (0.0 - 1.0 sigma)
                             │                       │                       │
                             └───────────────────────┼───────────────────────┘
                                                     ▼
                                            Empirical Robustness
                                                  Profile
```

---

## 2. Scientific Principles & Non-Causal Grounding

1. **Empirical Stress Testing $\neq$ Production Guarantee**: High stability under simulated noise or missingness does not guarantee immunity against real-world operational hazards, unmodeled concept drift, or pipeline outages.
2. **Fixed-Model Evaluation $\neq$ Retraining**: Preprocessing and model weights are fitted strictly on the reference training split. Under stress testing, the fitted reference model is evaluated on perturbed evaluation data copies without refitting.
3. **Strict Scenario Isolation**: Each scenario and each intensity level branches from an untouched copy of the original baseline dataset. Perturbations are never cumulative.
4. **Direction-Aware Degradation**: Normalized degradation accounts for metric optimization direction (drop in $R^2$/$F1$ vs increase in MAE/RMSE).
5. **Sample Size Safety Safeguards**: Datasets with $N < 30$ observations automatically yield `INSUFFICIENT_EVIDENCE` status.

---

## 3. Architecture

```text
src/
└── ml/
    └── robustness/
        ├── __init__.py                     # Module exports
        ├── robustness_schema.py            # Enums, intensity definitions, thresholds, caveats
        ├── perturbation_strategies.py      # Deterministic perturbation functions (6 categories)
        ├── perturbation_engine.py          # Scenario coordinator & isolation enforcer
        ├── robustness_evaluator.py         # Direction-aware degradation & paired bootstrap CIs
        ├── robustness_scorer.py            # Empirical Robustness Score (0-100) & profile aggregator
        ├── robustness_recommendations.py   # Prioritized empirical guidance
        └── robustness_runner.py            # End-to-end benchmark orchestrator

src/services/
└── robustness_service.py                   # Service layer & SQLite registry (data/registry.db)

tests/
└── test_robustness.py                      # Comprehensive test suite (22 tests)
```

---

## 4. Supported Task Families & Primary Metrics

| Task Family | Primary Metric | Direction | Secondary Metrics |
| :--- | :--- | :--- | :--- |
| **Regression** | $R^2$ | HIGHER_IS_BETTER | MAE, RMSE, MAPE |
| **Binary Classification** | $F1$ Score | HIGHER_IS_BETTER | Accuracy, Precision, Recall, ROC-AUC, PR-AUC |
| **Multiclass Classification** | Macro $F1$ | HIGHER_IS_BETTER | Accuracy, Weighted $F1$, Macro Precision, Macro Recall |
| **Multilabel Classification** | Micro $F1$ | HIGHER_IS_BETTER | Macro $F1$, Weighted $F1$, Hamming Loss, Jaccard Score |

---

## 5. Perturbation Scenarios & Intensity Levels

### A. Missingness Shift
- **Mechanism**: Artificially masks feature values using MCAR (Missing Completely at Random) sampling.
- **Intensities**: `[0.0, 0.05, 0.10, 0.20, 0.30, 0.50]` (0% to 50% masked).
- **Guarantees**: Target columns and identifiers are strictly protected.

### B. Outlier Shift
- **Mechanism**: Injects extreme values ($\pm 4.0\sigma$ from feature mean) into numeric columns.
- **Intensities**: `[0.0, 0.01, 0.02, 0.05, 0.10]` (0% to 10% outlier rows).
- **Guarantees**: Target columns protected; returns `NOT_APPLICABLE` if no numeric features exist.

### C. Distribution Shift
- **Mechanism**: Controlled additive mean shift: $x' = x + (\text{intensity} \times \sigma)$.
- **Intensities**: `[0.0, 0.10, 0.25, 0.50, 1.00]` standard deviations.
- **Guarantees**: Preserves variance and feature rank ordering while shifting central tendency.

### D. Category Shift
- **Mechanism**: Replaces categorical values with novel out-of-vocabulary tokens (`"__UNSEEN_SYNTHETIC_CATEGORY__"`).
- **Intensities**: `[0.0, 0.05, 0.10, 0.20, 0.30]` (0% to 30% unseen rate).
- **Guarantees**: Returns `NOT_APPLICABLE` if no categorical features exist; preprocessor handles unknown levels gracefully.

### E. Gaussian Noise
- **Mechanism**: Adds zero-mean Gaussian noise: $x' = x + \mathcal{N}(0, (\text{intensity} \times \sigma)^2)$.
- **Intensities**: `[0.0, 0.10, 0.25, 0.50, 1.00]` standard deviations.
- **Guarantees**: Numeric features only; target columns untouched.

### F. Class Imbalance Stress
- **Mechanism**: Controlled subsampling of minority class observations in evaluation data.
- **Intensities**: `[1.0, 0.80, 0.50, 0.30, 0.10]` minority retention ratio (100% down to 10%).
- **Guarantees**: Classification tasks only; returns `NOT_APPLICABLE` for regression and multilabel tasks.

---

## 6. Metric Degradation & Robustness Scoring

### Direction-Aware Degradation

For **Higher-is-Better** metrics ($R^2, F1, \text{Accuracy}$):
$$\text{Relative Degradation (\%)} = \max\left(0, \frac{\text{Metric}_{\text{baseline}} - \text{Metric}_{\text{stressed}}}{\max(|\text{Metric}_{\text{baseline}}|, 10^{-4})}\right) \times 100\%$$

For **Lower-is-Better** metrics ($\text{MAE}, \text{RMSE}, \text{Hamming Loss}$):
$$\text{Relative Degradation (\%)} = \max\left(0, \frac{\text{Metric}_{\text{stressed}} - \text{Metric}_{\text{baseline}}}{\max(|\text{Metric}_{\text{baseline}}|, 10^{-4})}\right) \times 100\%$$

$$\text{Normalized Degradation} = \min(100.0, \max(0.0, \text{Relative Degradation}))$$

### Status Classification Thresholds

| Degradation Range | Status | Interpretation |
| :--- | :--- | :--- |
| $\Delta \ge +1.0\%$ | `IMPROVED` | Performance increased under perturbation |
| $0.0\% \le \text{Degradation} \le 5.0\%$ | `ROBUST` | Stable performance under tested stress |
| $5.0\% < \text{Degradation} \le 15.0\%$ | `SLIGHT_DEGRADATION` | Minor observed sensitivity |
| $15.0\% < \text{Degradation} \le 30.0\%$ | `MODERATE_DEGRADATION` | Notable vulnerability |
| $30.0\% < \text{Degradation} \le 50.0\%$ | `HIGH_DEGRADATION` | Severe sensitivity to perturbation |
| $\text{Degradation} > 50.0\%$ | `SEVERE_DEGRADATION` | Critical failure under stress |

### Empirical Robustness Score ($0\text{--}100$)

For each applicable scenario $s$:
$$\text{Score}_s = 100.0 - \frac{1}{|I_{>0}|} \sum_{i \in I_{>0}} \text{Normalized Degradation}(s, i)$$

The overall **Empirical Robustness Score** is the unweighted arithmetic mean across all applicable scenarios:
$$\text{Robustness Score} = \frac{1}{|S_{\text{applicable}}|} \sum_{s \in S_{\text{applicable}}} \text{Score}_s$$

*Note: Scenarios with `NOT_APPLICABLE` status are excluded from scoring so the model is not penalized.*

### Important Interpretation: Overall Score $\neq$ Worst-Case Robustness
The **Empirical Robustness Score** summarizes average stability across all applicable stress tests and across mild-to-severe intensities. 
In contrast, **Worst-Case Degradation** isolates the single most severe observed stress condition (e.g., $1.0\sigma$ distribution shift producing $100\%$ degradation).
- An overall score of $81.8/100$ indicates that across the full battery of missingness, outliers, and noise tests, model degradation remained moderate or low on average.
- An overall score of $81.8/100$ does **not** imply that maximum degradation was capped at $18.2\%$. High resilience to missing data can co-exist with acute vulnerability to unnormalized distribution shifts.

---

## 7. Bootstrap Uncertainty Estimation

When evaluation sample size $N \ge 30$, non-parametric percentile bootstrap calculates 95% confidence intervals for the performance difference $\Delta = \text{Metric}_{\text{stressed}} - \text{Metric}_{\text{baseline}}$ across $B = 1000$ iterations with deterministic seed ($42$):

1. **Matched Paired Bootstrap ($N = M$)**:
   - Used for Missingness, Outliers, Distribution Shift, Category Shift, and Gaussian Noise where the evaluation rows match 1-to-1.
   - Resamples common observation indices: $\text{idx} \sim \text{Uniform}(1, N)$ with replacement.
   - Re-evaluates baseline predictions on $\text{idx}$ and stressed predictions on $\text{idx}$.
   - Computes $\Delta^{(b)} = \text{Metric}(y_{\text{true}}[\text{idx}], y_{\text{stressed}}[\text{idx}]) - \text{Metric}(y_{\text{true}}[\text{idx}], y_{\text{baseline}}[\text{idx}])$.
2. **Two-Sample Bootstrap ($M < N$)**:
   - Applied when sample lengths differ (specifically in Class Imbalance stress where minority observations are subsampled).
   - Draws independent bootstrap resamples for the baseline and stressed evaluation sets before taking the difference.
3. **Statistical Significance**:
   - If the 95% confidence interval $[CI_{\text{lower}}, CI_{\text{upper}}]$ does not encompass $0$, the performance shift under perturbation is flagged as statistically significant.

---

## 8. Feature Sensitivity: Model Input Features vs Profiling Metadata

Single-feature perturbation evaluates the degradation of the model when Gaussian noise ($1.0\sigma$) or category masking ($30\%$) is isolated to a single predictive column at a time.

### Distinction: Model Input Features ($X$) vs Dataset Profiling Metadata
- **Ordinary Tabular Datasets**: For a typical dataset (e.g. churn, housing), the tested features are the user's predictive variables ($X$, e.g. `age`, `income`, `tenure`).
- **Meta-Datasets (`synthetic_dataset.csv`)**: In DataInsight AI's core benchmark dataset, the task is predicting `quality_score`. Each observation in this dataset represents a dataset profile, whose predictive input columns ($X$) *are* dataset quality metrics (`missing_percentage`, `class_imbalance`, `majority_ratio`, `max_missing_column`, etc.).
- Under feature sensitivity testing, these metrics appear in the sensitivity ranking because **they are the literal input features ($X$) fed into the model**, not external profiling metadata generated during the test.

---

## 9. Example Empirical Stress-Test Benchmark Output (`RB-0003`)

```text
==========================================================================================
 MODEL ROBUSTNESS & RESILIENCE BENCHMARK (RB-0003)
==========================================================================================
Reference Dataset   : DS-0001
Model Architecture  : Random Forest (regression)
Evaluated Target    : quality_score
Primary Metric      : R2
Baseline Metric     : 0.7167
Robustness Score    : 81.8/100 [MODERATE_DEGRADATION]
Worst-Case Stress   : distribution_shift at 1.00 sigma -> 100.0% degradation (SEVERE_DEGRADATION)
Strongest Scenario  : outliers
Weakest Scenario    : distribution_shift

Scenario Robustness Breakdown:
  - category_shift        : NOT_APPLICABLE   [NOT_APPLICABLE]
  - class_imbalance       : NOT_APPLICABLE   [NOT_APPLICABLE]
  - missingness           : 79.6/100         [MODERATE_DEGRADATION]
  - outliers              : 93.4/100         [SLIGHT_DEGRADATION]
  - distribution_shift    : 61.9/100         [HIGH_DEGRADATION]
  - noise                 : 92.4/100         [SLIGHT_DEGRADATION]

Top Feature Sensitivities:
  * class_imbalance     : 27.5% degradation under Gaussian Noise (1.0 sigma) [MODERATE_DEGRADATION]
  * majority_ratio      : 16.2% degradation under Gaussian Noise (1.0 sigma) [MODERATE_DEGRADATION]
  * max_missing_column  : 9.8% degradation under Gaussian Noise (1.0 sigma) [SLIGHT_DEGRADATION]
  * missing_percentage  : 5.1% degradation under Gaussian Noise (1.0 sigma) [SLIGHT_DEGRADATION]
  * max_outlier_column  : 4.4% degradation under Gaussian Noise (1.0 sigma) [ROBUST]
==========================================================================================
```

*Note: This run reflects an empirical stress-test on synthetic dataset DS-0001 (`data/synthetic_dataset.csv`), where dataset profile metrics serve as the predictive input features for `quality_score`.*

---

## 10. Database Persistence & Provenance Lineage

Tables in `data/registry.db`:
1. `robustness_benchmarks`:
   - `benchmark_id`: Sequential ID `RB-0001`, `RB-0002`...
   - `reference_version_id`: Reference dataset version
   - `evaluation_version_id`: Evaluation dataset version
   - `model_name`, `task_type`, `primary_metric`, `baseline_metric`
   - `robustness_score`, `overall_status`
   - `worst_case_degradation`, `worst_case_scenario`, `worst_case_intensity`
   - `benchmark_data`: Complete serialized JSON
2. `robustness_results`:
   - Individual scenario results per intensity level
   - Foreign key: `benchmark_id` references `robustness_benchmarks`
3. `lineage_links`:
   - `dataset_version` $\xrightarrow{\text{ROBUSTNESS\_BENCHMARKED}}$ `robustness_benchmark`
   - `experiment` $\xrightarrow{\text{ROBUSTNESS\_STRESS\_TESTED}}$ `robustness_benchmark`

---

## 11. REST API Reference

- `POST /api/monitoring/robustness`: Run benchmark with version IDs or uploaded CSV files.
- `GET /api/monitoring/robustness`: List benchmark summaries with filters (`reference_version_id`, `status`, `limit`, `offset`).
- `GET /api/monitoring/robustness/{benchmark_id}`: Retrieve full benchmark report.
- `GET /api/monitoring/robustness/{benchmark_id}/scenarios`: Retrieve detailed scenario results and curve points.

---

## 12. CLI Commands

- `benchmark-robustness`: Execute benchmark via CLI:
  ```powershell
  python main.py benchmark-robustness --reference DS-0001 --model "Random Forest" --task regression --target quality_score
  ```
- `list-robustness`: List all historical robustness benchmarks:
  ```powershell
  python main.py list-robustness
  ```
- `show-robustness <benchmark_id>`: Display detailed benchmark report and recommendations:
  ```powershell
  python main.py show-robustness RB-0001
  ```

---

## 13. Mandatory Scientific Caveats

1. Robustness benchmark results are empirical stress-test observations under simulated perturbations and do not guarantee real-world or production reliability.
2. Observed degradation under perturbation reflects sensitivity of the specific evaluated pipeline, not causal proof of real-world failure mechanisms.
3. Perturbation scenarios are applied strictly to copies of evaluation data without modifying the reference training baseline.
4. Fixed-model evaluation tests the resilience of the currently fitted model without refitting preprocessing or retraining.
5. Small sample sizes ($N < 30$ observations) lack adequate statistical power for reliable robustness conclusions.
6. Synthetic missingness, noise, and outlier perturbations provide controlled benchmarks rather than exact simulations of complex operational data corruption.
