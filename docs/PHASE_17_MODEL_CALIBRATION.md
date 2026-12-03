# Phase 17: Model Calibration & Decision Reliability

## 1. Objective

Phase 17 establishes the **Model Calibration & Decision Reliability** layer of DataInsight AI.
While Phase 16 determines **which model performs best** under cross-validation benchmarking, Phase 17 answers the critical decision-making question:

> **"When a model makes a prediction with a given confidence or probability, does that confidence match its actual observed correctness?"**

Predictive accuracy does not imply probability calibration. Phase 17 provides an **empirical probability calibration and decision threshold analysis framework**, strictly avoiding causal assertions, unsupported claims, or automated model replacement.

```text
PHASE 12 ──────▶ PHASE 13 ──────▶ PHASE 14 ──────▶ PHASE 15 ──────▶ PHASE 16 ──────▶ PHASE 17
Dataset           Dataset          Performance       Robustness       Model            Model Calibration
Versioning        Drift Engine     Monitoring        Benchmark        Benchmarking     & Decision Reliability
("Which dataset?")("What changed?")("Performance?") ("Stress test?") ("Which model?")   ("Can probabilities be trusted?")
```

---

## 2. Scientific Principles & Non-Causal Grounding

1. **Predictive Accuracy $\neq$ Probability Calibration**:
   - High discrimination (AUC, F1, Accuracy) does not guarantee well-calibrated probabilities.
   - Classification decisions relying on raw default thresholds ($0.5$) without calibration can lead to misallocated operational risks.
2. **Strict Data Leakage Prevention**:
   - OOF predictions are generated from outer held-out folds. Calibration-method comparisons fit preprocessing and calibration inside each outer training fold; each outer validation fold is held out for evaluation.
   - Separate evaluation-version comparison fits preprocessing and the model on the reference version only, then evaluates on the evaluation version. Evaluation labels are not used to fit the model or select calibration parameters.
3. **Non-Causal Terminology**:
   - We report *"observed calibration"*, *"empirical calibration"*, *"confidence alignment"*, *"observed coverage"*, and *"calibration error"*.
   - We explicitly disclaim *"true objective probabilities"*, *"unconditionally calibrated models"*, or universal production guarantees.
4. **Transparent Binning & Multi-Class Decomposition**:
   - 10 equal-width bins $[0.0, 0.1), \dots, [0.9, 1.0]$ with sample counts, mean predicted probability, observed empirical accuracy, and bin-level absolute error.
   - Multi-class models are evaluated via **macro-averaged ECE** and **class-wise one-vs-rest decomposition**.
   - Multi-label models are evaluated across each binary label dimension independently plus macro summary.
   - Regression models receive `NOT_APPLICABLE` status with explicit scientific caveats explaining why probability calibration applies to probabilistic classifiers, rather than fabricating non-probabilistic metrics.
5. **Sample Size Safety Policies**:
   - Sample sizes below $N < 30$ observations yield `INSUFFICIENT_EVIDENCE`.

---

## 3. Architecture

```text
src/
└── ml/
    └── calibration/
        ├── __init__.py                     # Package exports
        ├── calibration_schema.py           # Enums, Pydantic schemas, prototypes, caveats
        ├── calibration_evaluator.py        # Core metrics (Brier, ECE, MCE, Log Loss, Curves, Thresholds)
        ├── oof_calibration_engine.py       # Zero-leakage out-of-fold probability generator
        ├── calibration_method_comparator.py# None vs Platt (Sigmoid) vs Isotonic comparison
        └── calibration_runner.py           # End-to-end benchmark orchestrator

src/services/
└── calibration_service.py                  # Service layer & SQLite registry (data/registry.db)

tests/
└── test_model_calibration.py               # 26 unit and integration tests (A-Z)
```

---

## 4. Key Metrics & Evaluation Components

| Component | Metric / Artifact | Description |
| :--- | :--- | :--- |
| **Probability Quality** | Brier Score | Mean squared difference between predicted probabilities and observed binary outcomes; lower is better. Multiclass Brier sums squared class-wise errors per row before averaging. |
| **Information Loss** | Log Loss | Cross-entropy loss penalizing overconfident incorrect predictions; lower is better. |
| **Calibration Error** | ECE (Expected Calibration Error) | Weighted average absolute difference between mean predicted probability and empirical frequency across occupied equal-width bins. |
| **Worst-Case Error** | MCE (Maximum Calibration Error) | Maximum absolute difference between mean predicted probability and empirical frequency across occupied bins. |
| **Reliability Diagram** | Calibration Curve Points | Mean predicted probability vs empirical frequency plotted against the perfect-calibration diagonal $y = x$. Visual proximity is not proof of calibration. |
| **Error Diagnostics** | Confidence vs Error Analysis | Buckets predicted-class confidence $\max(p, 1-p)$ and compares empirical accuracy/error; high-confidence error alerts require at least three observations. |
| **Decision Thresholds** | Threshold Sweep | Evaluates thresholds from $0.1$ to $0.9$ (step $0.1$), computing precision, recall, specificity, accuracy, and F1. Best threshold maximizes observed benchmark F1 only. |
| **Method Comparison** | Platt Sigmoid vs Isotonic | Compares OOF results with calibration and preprocessing isolated inside each outer training fold. |

---

## 5. Calibration Status Prototype

| ECE Range | Status | Interpretation |
| :--- | :--- | :--- |
| $\text{ECE} \le 0.05$ | `WELL_CALIBRATED` | Predicted probabilities closely align with empirical frequencies. |
| $0.05 < \text{ECE} \le 0.10$ | `MODERATE_CALIBRATION_ERROR` | Project-configured interpretation threshold; not a universal standard. |
| $0.10 < \text{ECE} \le 0.20$ | `HIGH_CALIBRATION_ERROR` | Project-configured interpretation threshold; not a universal standard. |
| $\text{ECE} > 0.20$ | `SEVERE_CALIBRATION_ERROR` | Project-configured interpretation threshold; not a universal standard. |
| $N < 30$ or any occupied bin has fewer than 3 observations | `INSUFFICIENT_EVIDENCE` | Evidence is insufficient for a categorical status conclusion. |
| Classification model lacks `predict_proba()` | `PROBABILITY_UNAVAILABLE` | Decision scores are not converted into probabilities. |
| Regression | `NOT_APPLICABLE` | Probability calibration applies to classification models. |

These ECE boundaries are prototype project settings, not universal scientific standards. Brier score, log loss, discrimination, predictive performance, robustness, and calibration remain separate quantities.

---

## 6. API Endpoints & CLI Commands

### FastAPI Endpoints (`src/api.py` v17.0)

| Method | Route | Description |
| :--- | :--- | :--- |
| `POST` | `/api/model-calibration` | Run and persist a model calibration benchmark (accepts file or registered version ID). |
| `GET` | `/api/model-calibration` | List historical calibration reports. |
| `GET` | `/api/model-calibration/{id}` | Retrieve complete calibration report by ID (`CR-XXXX`). |
| `GET` | `/api/model-calibration/{id}/bins` | Retrieve 10-bin reliability diagram points. |
| `GET` | `/api/model-calibration/{id}/thresholds`| Retrieve threshold sweep matrix ($0.1$ to $0.9$). |
| `GET` | `/api/model-calibration/{id}/comparison`| Retrieve calibration method comparison (None, Sigmoid, Isotonic). |

### CLI Subcommands (`main.py`)

```bash
# Run model calibration on a registered dataset version
python main.py calibrate-model --reference DS-0001 --model "Random Forest Classifier" --task binary --target target_col

# List all calibration reports
python main.py list-calibration

# Show report details
python main.py show-calibration CR-0001

# Compare calibration methods (Uncalibrated vs Platt vs Isotonic)
python main.py compare-calibration CR-0001
```

---

## 7. Frontend UI Tab

Added a dedicated **Model Calibration** tab in `frontend/src/App.jsx` with:
- **Interactive Execution Form**: Select candidate model, task type, target column, cross-validation folds, and optional evaluation version.
- **KPI Summary Cards**: Brier Score, ECE, MCE, Log Loss, Calibration Status badge, and Best F1 Threshold.
- **Interactive Reliability Diagram**: Recharts Scatter plot comparing empirical bin frequency vs mean predicted probability with a $y = x$ reference diagonal.
- **Probability Bins Table**: Tabular breakdown of 10 bins with sample counts, confidence, accuracy, and error.
- **Confidence vs Error Breakdown**: Metric cards highlighting high-confidence errors and error distribution across confidence quartiles.
- **Threshold Sensitivity Curve**: Line chart tracking Precision, Recall, and F1 across threshold sweeps ($0.10$ - $0.90$).
- **Calibration Method Impact**: Comparative table showing $\Delta\text{ECE}$ and $\Delta\text{Brier}$ for Uncalibrated, Platt Sigmoid, and Isotonic Regression.
- **Historical Reports Table**: Quick inspection and switching between past reports.

---

## 8. Verification Results

Run Phase 17 tests with `python -m pytest tests/test_model_calibration.py`, the full repository suite with `python -m pytest`, and the frontend build from `frontend/` with `npm run build`. Report results from the current environment rather than relying on historical or unverified test counts.

## 9. Integration and Limitations

- Phase 12 dataset version IDs are stored on reports and existing lineage links are reused.
- When a Phase 16 benchmark ID is supplied, its performance, CV stability, robustness score, and XAI context are attached; calibration does not rerank models.
- Matching existing Phase 13 drift and Phase 14 performance reports are included when available. They are not recomputed here, and drift is not claimed to cause a calibration change.
- Optional Phase 15 simulated-perturbation calibration is labeled separately from observed version evaluation.
- Phase 10 experiment provenance and Phase 11 leakage scans are not automatically executed by this service.
- No uncertainty interval is currently computed for Brier score, ECE, calibration gaps, or threshold metrics. Sparse-bin safeguards do not replace statistical confidence intervals.
- Results are empirical and protocol-specific; they do not establish future or production reliability.

> Calibration describes empirical agreement between predicted probabilities and observed outcomes under the specified evaluation protocol. It does not establish future or production reliability.
