# Phase 18: Prediction Risk, Selective Prediction & Abstention Intelligence

## 1. Objective

Phase 18 builds the **Prediction Risk, Selective Prediction & Abstention Intelligence** layer of DataInsight AI.
Following Phase 17's assessment of probability calibration ("*Can I trust the model's confidence?*"), Phase 18 addresses the next operational question:

> **"When should the system make a prediction, when should it flag the prediction as risky, and when should it abstain?"**

Phase 18 connects **coverage and risk inseparably**, ensuring that performance gains achieved through rejection are never reported without their associated coverage loss.

```text
PHASE 12 ──────▶ PHASE 13 ──────▶ PHASE 14 ──────▶ PHASE 15 ──────▶ PHASE 16 ──────▶ PHASE 17 ──────▶ PHASE 18
Dataset           Dataset          Performance       Robustness       Model            Model Calibration Selective Prediction
Versioning        Drift Engine     Monitoring        Benchmark        Benchmarking     & Calibration     & Abstention
("Which data?")   ("What changed?")("Degradation?")  ("Stress test?") ("Which model?") ("Calibrated?")  ("Predict or abstain?")
```

---

## 2. Scientific & Statistical Principles

1. **Inseparability of Risk and Coverage**:
   - High selective accuracy (e.g. 95%) achieved by abstaining on 40% of observations is not a general model improvement.
   - The engine always reports coverage and selective risk jointly.
2. **Strict Data Leakage Prevention**:
   - Selective prediction metrics, risk-coverage curves, and observed operating points are evaluated strictly on **out-of-fold (OOF)** predictions.
   - Preprocessing and model fitting occur strictly within outer training folds.
   - Test/evaluation labels are never accessed during threshold determination.
3. **Non-Causal Evidence Terminology**:
   - The engine reports *"observed selective risk"*, *"empirical risk reduction"*, *"observed operating point"*, and *"confidence alignment"*.
   - The system never claims that abstention guarantees correctness, that a threshold is an "optimal production policy", or that drift caused risk degradation.
4. **Sample Size Safety Policies**:
   - Minimum dataset sample size: $N < 30 \implies \text{INSUFFICIENT\_EVIDENCE}$.
   - Accepted subset support: accepted count $< 30 \implies \text{LOW\_SUPPORT}$; accepted count $< 10 \implies \text{INSUFFICIENT\_ACCEPTED\_SAMPLE}$.

---

## 3. Mathematical Methodology

### Core Definitions
- **Coverage**:
  $$\text{Coverage} = \frac{\text{Accepted Predictions}}{N}$$
- **Abstention Rate**:
  $$\text{Abstention Rate} = 1 - \text{Coverage} = \frac{\text{Rejected Predictions}}{N}$$
- **Selective Risk**:
  $$\text{Selective Risk} = \frac{\text{Errors among accepted predictions}}{\text{Accepted predictions}}$$
- **Observed Selective Risk Reduction**:
  $$\text{Risk Reduction} = \frac{\text{Risk}_{100\%} - \text{Risk}_{\text{selective}}}{\text{Risk}_{100\%}}$$

### Confidence Definitions
- **Binary & Multiclass Classification**:
  $$c_i = \max_j P(y = j \mid x_i)$$
  $$\hat{y}_i = \arg\max_j P(y = j \mid x_i)$$
- **Multilabel Classification**:
  For each label $l$: $c_{il} = \max(p_{il}, 1 - p_{il})$.
  Sample-level confidence:
  - $\text{MIN\_LABEL\_CONFIDENCE}$ (default conservative rule): $c_i = \min_l c_{il}$.
  - $\text{MEAN\_LABEL\_CONFIDENCE}$: $c_i = \frac{1}{L} \sum_{l=1}^L c_{il}$.

### Area Under the Risk-Coverage Curve (AURC)
Numerical integration over the empirical Risk-Coverage curve sorted by coverage ascending using the trapezoidal rule:
$$\text{AURC} = \sum_{i=1}^{M-1} \frac{\text{Risk}_{i} + \text{Risk}_{i+1}}{2} \cdot (\text{Coverage}_{i+1} - \text{Coverage}_i)$$
Lower AURC indicates superior selective risk characteristics across coverage levels.
Normalized AURC:
$$\text{Normalized AURC} = \frac{\text{AURC}}{\text{Risk}_{100\%}}$$

---

## 4. Architecture

```text
src/
└── ml/
    └── selective_prediction/
        ├── __init__.py                 # Exports schemas, runners, analyzers
        ├── selective_schema.py         # Enums, thresholds, caveats
        ├── confidence_analyzer.py      # Confidence extraction, 10-bucket distribution, high-conf error
        ├── risk_coverage.py            # Risk-Coverage curve, AURC, key checkpoints
        ├── threshold_analyzer.py       # Threshold sweep (0.50-0.95), operating points, risk matrix
        ├── class_selective_analysis.py # Per-class / per-label selective performance & risk flags
        ├── abstention_engine.py        # Non-destructive human review queue construction
        ├── selective_evaluator.py      # Paired bootstrap uncertainty & joint performance gain
        ├── selective_comparator.py     # Calibration, robustness, and drift cross-comparisons
        └── selective_runner.py         # End-to-end evaluation orchestrator

src/services/
└── selective_prediction_service.py     # SQLite persistence, lineage tracking, service orchestration

tests/
└── test_selective_prediction.py        # 33 unit, integration, API, and CLI tests
```

---

## 5. Supported Tasks & Guards

| Task Type | Support Level | Methodology |
| :--- | :--- | :--- |
| **Binary Classification** | Full Support | Out-of-fold class probabilities, threshold sweep ($0.50\text{–}0.95$), risk-coverage curve. |
| **Multiclass Classification** | Full Support | Maximum predicted probability confidence, class-wise selective breakdown, macro F1. |
| **Multilabel Classification** | Full Support | Per-label confidence and selective risk, Hamming loss, conservative min/mean aggregation. |
| **Regression** | `SELECTIVE_PREDICTION_NOT_APPLICABLE` | Point regression estimates lack probabilistic confidence semantics; pseudo-confidence is rejected. |

---

## 6. Observed Operating Points

Operating points are descriptive benchmark characteristics and must never be represented as automated production policies:
- **Highest Coverage under Risk Target**: Identifies maximum coverage achieving $\text{Selective Risk} \le \text{Target}$ (e.g. $\le 10\%$).
- **Lowest Risk above Coverage Target**: Identifies minimum selective risk retaining $\text{Coverage} \ge \text{Target}$ (e.g. $\ge 70\%$).
- **Best F1 Operating Point**: Identifies threshold maximizing observed F1 on accepted observations.

All operating points are explicitly labeled:
`OBSERVED_BENCHMARK_OPERATING_POINT`

---

## 7. Human Review Queue

The human review queue identifies high-priority observations for human inspection without altering or retraining the model:
1. **`HIGH_CONFIDENCE_ERROR`** (Priority 3): Observations predicted with confidence $\ge 0.80$ whose ground-truth outcome was incorrect.
2. **`ABSTAINED`** (Priority 2): Observations whose confidence fell below the benchmark operating point threshold.
3. **`CLASS_SPECIFIC_HIGH_RISK`** (Priority 1): Predictions belonging to classes with historically elevated selective risk.
4. **`LOW_CONFIDENCE`** (Priority 1): Observations in the low-confidence zone ($< 0.60$).

**Privacy Protection**: No raw feature matrices, column vectors, or sensitive personal data are persisted. Only stable observation identifiers and summary diagnostics are stored.

---

## 8. Integration with Prior Phases

- **Phase 12 (Dataset Versioning)**: Reports track `reference_version_id` and `evaluation_version_id` via lineage links (`SELECTIVE_EVALUATED_ON`, `SELECTIVE_CROSS_VERSION_EVALUATED_ON`).
- **Phase 13 (Dataset Drift)**: Cross-references drift scores with selective risk changes without asserting causality.
- **Phase 14 (Performance Monitoring)**: Compares full-coverage degradation against selective-risk degradation.
- **Phase 15 (Robustness)**: Supports optional stress testing evaluating whether confidence remains useful under synthetic perturbations.
- **Phase 16 (Model Benchmarking)**: Links selective reports to benchmark IDs (`SELECTIVE_BENCHMARK_BASED_ON`).
- **Phase 17 (Model Calibration)**: Links to calibration report IDs (`SELECTIVE_CALIBRATION_BASED_ON`), comparing Uncalibrated vs Sigmoid vs Isotonic selective behavior.

---

## 9. SQLite Persistence Schema

Stored in `data/registry.db`:
- `selective_prediction_reports`: Summary records with sequential `SR-XXXX` IDs.
- `selective_risk_coverage`: Curve data points (coverage, accepted count, selective risk, accuracy).
- `selective_threshold_results`: Confidence threshold sweeps ($0.50$ to $0.95$).
- `selective_class_results`: Class-wise selective risk, precision, recall, and support flags.
- `selective_review_flags`: Prioritized human review queue entries.

---

## 10. REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/selective-prediction/evaluate` | Execute and persist selective prediction evaluation. |
| `GET` | `/api/selective-prediction` | List historical reports with optional filtering. |
| `GET` | `/api/selective-prediction/{id}` | Retrieve complete serialized report JSON. |
| `GET` | `/api/selective-prediction/{id}/risk-coverage` | Retrieve Risk-Coverage curve points. |
| `GET` | `/api/selective-prediction/{id}/thresholds` | Retrieve threshold sweep results. |
| `GET` | `/api/selective-prediction/{id}/classes` | Retrieve class-wise selective metrics. |
| `GET` | `/api/selective-prediction/{id}/review-flags` | Retrieve human review queue flags. |
| `GET` | `/api/selective-prediction/{id}/comparison` | Retrieve calibration, robustness, and drift comparisons. |

---

## 11. CLI Commands

```bash
# Run selective prediction evaluation on a registered version
python main.py selective-prediction --reference DS-0001 --model "Random Forest Classifier" --task binary --target target_col

# List historical selective prediction reports
python main.py list-selective

# Display full report details and curves
python main.py show-selective SR-0001

# Display cross-comparisons (Calibration × Robustness × Drift)
python main.py compare-selective SR-0001
```

---

## 12. Scientific Limitations

1. **Empirical Evidence, Not Future Guarantees**: Selective risk describes historical performance on the evaluated dataset split and does not guarantee operational safety.
2. **Threshold Context**: Confidence thresholds are benchmark-configured operating points, not production deployment policies.
3. **AURC Distribution Sensitivity**: AURC values depend on the evaluation distribution and sample ranking; cross-dataset comparisons require qualification.
4. **Calibration vs Selective Risk**: A well-calibrated model does not automatically have low selective risk, nor does low selective risk imply good calibration.
5. **High-Confidence Mistakes**: Models can make overconfident errors even under low aggregate ECE.
6. **Sample Size Instability**: Small accepted sample sizes ($< 30$) carry elevated uncertainty.
7. **Distribution Shift**: Dataset drift can invalidate historical operating characteristics.
8. **Class Imbalance**: Distortions in minority class support can obscure aggregate selective metrics.
9. **Multilabel Aggregation**: Multilabel sample confidence requires explicit aggregation rules (min or mean).
10. **No Automatic Decisions**: Calibrated models are not automatically deployed, and abstained samples are not automatically modified.
11. **Human Review**: Flagged observations are decision-support aids, not clinical or automated diagnoses.
12. **Correlation vs Causation**: Association between drift and risk degradation does not establish causality.
13. **Synthetic Data**: Synthetic benchmark profiles are explicitly labeled as synthetic.
14. **Decision Scope**: Selective prediction metrics assist human decision-makers rather than replacing domain review.
