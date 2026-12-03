# Phase 14 — Empirical Model Performance Monitoring & Drift Impact Engine

## 1. Motivation

In classical MLOps workflows, monitoring systems often stop at statistical distribution shift detection. Detecting that a feature's distribution changed (Phase 13 dataset drift) answers the descriptive question: *"Did the data change?"*

However, production machine learning requires answering the operational question:
> **"When the dataset changed between versions, did model performance actually degrade?"**

Statistical dataset drift and model degradation are not synonymous. Treating them as identical produces false alerts, unnecessary retraining cycles, and misleading operational diagnostics. Phase 14 implements a mathematically rigorous, empirical performance monitoring and drift impact engine designed to measure, contextualize, and explain performance changes without inferring unwarranted causal mechanisms.

---

## 2. Dataset Drift vs Model Degradation

The governing principle of Phase 14 is:

$$\text{Dataset Drift} \neq \text{Model Degradation}$$

```
                ┌───────────────────────────────┐
                │   Observed Distribution Shift │
                │      (Phase 13 Drift Score)   │
                └───────────────┬───────────────┘
                                │
                 Is drift along predictive boundaries?
                                │
                ┌───────────────┴───────────────┐
                ▼                               ▼
       Shift in Invariant /             Shift in Decision
       Uninformative Features               Boundaries
                │                               │
                ▼                               ▼
        Model Performance               Empirical Model
         Remains Stable                   Degradation
         (High Robustness)              (High Drift Impact)
```

### Strict Non-Causal Semantics
Observational monitoring across two dataset versions does not constitute a randomized controlled experiment. Therefore, Phase 14 strictly avoids causal assertions:
- **Disallowed Language**: *"Drift caused the model to degrade"*, *"Feature age broke the classifier"*.
- **Mandatory Canonical Language**:
  - *"Performance decreased following the observed distribution shift."*
  - *"Empirical performance change is associated with the dataset transition."*
  - *"Potential drift impact."*
  - *"Empirical performance degradation."*

---

## 3. Architecture

Phase 14 seamlessly connects Phase 12 (Dataset Identity & Lineage), Phase 13 (Multi-Vector Dataset Drift), and Phase 10 (Experiment Lab):

```text
Reference Dataset (DS-0001)           Current Dataset (DS-0005)
          │                                     │
          ├─────────────────┬───────────────────┤
          │                 │                   │
          ▼                 │                   ▼
   Reference Model          │            Evaluate Same Model
   Fitted on Ref Train      │            Without Refitting
          │                 │                   │
          ▼                 ▼                   ▼
    Ref Test Metrics   Phase 13 Drift    Current Eval Metrics
          │                 │                   │
          └────────────┬────┴───────────────────┘
                       │
                       ▼
          Performance Comparison Engine
            - Metric Deltas & Relative %
            - Paired Bootstrap Uncertainty (95% CI)
                       │
                       ▼
          Drift Impact Assessment
            - 5-Component Impact Score (0–100)
            - Severity: NO_EVIDENCE, LOW, MODERATE, HIGH, CRITICAL
            - Empirical Robustness Indicator (0–100)
            - Feature Drift × Model Importance Overlap
                       │
                       ▼
          Lineage & Persistence (registry.db: PM-XXXX)
```

---

## 4. Evaluation Protocol

To ensure defensible evaluation shifts without data leakage:
1. **Model Compatibility Check**: Validates task type equality, target column existence, feature schema completeness, and target class domain preservation.
2. **Reference Fitting**: Preprocessors (`LabelEncoder`, `SimpleImputer`, `StandardScaler`) and candidate model architectures are fitted strictly on the Reference training split (`test_size=0.2`, `random_seed=42`).
3. **Reference Evaluation**: Evaluated on Reference test split (`X_test_ref`, `Y_test_ref`).
4. **Current Evaluation**: The Current dataset is transformed using the reference-fitted preprocessors **strictly without refitting**, and predicted by the exact reference model.
5. **Evaluation Shift Analysis**: Measures out-of-distribution performance on current data rather than running an artificial retraining benchmark.

---

## 5. Regression Monitoring

Supported Metrics:
- **MAE** (Mean Absolute Error) — *Lower is better*
- **RMSE** (Root Mean Squared Error) — *Lower is better*
- **R²** (Coefficient of Determination) — *Higher is better (Primary)*
- **MAPE** (Mean Absolute Percentage Error) — *Lower is better (evaluated when $|y| > 10^{-5}$)*

Deltas:
$$\Delta M = M_{\text{cur}} - M_{\text{ref}}$$
$$\Delta\% = \frac{M_{\text{cur}} - M_{\text{ref}}}{|M_{\text{ref}}| + 10^{-6}} \times 100\%$$

---

## 6. Binary Classification Monitoring

Supported Metrics:
- **Accuracy** — *Higher is better*
- **Precision** — *Higher is better*
- **Recall** — *Higher is better*
- **F1 Score** — *Higher is better (Primary)*
- **ROC-AUC** — *Higher is better*
- **PR-AUC** — *Higher is better (crucial for imbalanced classes)*

---

## 7. Multiclass Monitoring

Supported Metrics:
- **Accuracy** — *Higher is better*
- **Macro F1** — *Higher is better (Primary)*
- **Weighted F1** — *Higher is better*
- **Macro Precision** — *Higher is better*
- **Macro Recall** — *Higher is better*
- **Per-Class Breakdown**: Evaluates class-specific F1 deltas to expose disproportionate minority class deterioration.

---

## 8. Multilabel Monitoring

Supported Metrics:
- **Micro F1** — *Higher is better (Primary)*
- **Macro F1** — *Higher is better*
- **Weighted F1** — *Higher is better*
- **Hamming Loss** — *Lower is better*
- **Jaccard Score** — *Higher is better*
- **Subset Accuracy** — *Higher is better*
- **Per-Label Breakdown**: Evaluates individual risk/label detection quality across dataset versions.

---

## 9. Statistical Uncertainty

Observational metric deltas can fluctuate due to random sampling variance. Phase 14 computes non-parametric percentile bootstrap confidence intervals around performance differences rather than relying on ungrounded point estimates.

---

## 10. Bootstrap Method

For reference predictions $(y_{\text{true}}^{\text{ref}}, y_{\text{pred}}^{\text{ref}})$ and current predictions $(y_{\text{true}}^{\text{cur}}, y_{\text{pred}}^{\text{cur}})$:
1. Resample indices with replacement across $B = 1000$ iterations.
2. For iteration $b$, compute $\Delta^{(b)} = M_{\text{cur}}^{(b)} - M_{\text{ref}}^{(b)}$.
3. Extract empirical percentiles $[q_{\alpha/2}, q_{1-\alpha/2}]$ (default 95% CI: $[2.5\%, 97.5\%]$).
4. Statistical significance test:
   $$\text{Significant} \iff 0 \notin [q_{2.5\%}, q_{97.5\%}]$$
5. **Small Sample Guard**: When $N_{\text{ref}} < 30$ or $N_{\text{cur}} < 30$, bootstrap is bypassed and flagged as `INSUFFICIENT_EVIDENCE`.

---

## 11. Impact Assessment

### Composite Impact Score Formula
$$\text{Impact Score} = 0.50 \cdot S_{\text{perf}} + 0.20 \cdot S_{\text{drift}} + 0.10 \cdot S_{\text{target}} + 0.10 \cdot S_{\text{overlap}} + 0.10 \cdot S_{\text{conf}}$$

Where:
- $S_{\text{perf}} \in [0, 100]$: Normalized primary metric degradation magnitude.
- $S_{\text{drift}} \in [0, 100]$: Phase 13 composite drift score.
- $S_{\text{target}} \in \{0, 100\}$: 100 if target drift detected, else 0.
- $S_{\text{overlap}} \in [0, 100]$: Percentage of top model features that also drifted.
- $S_{\text{conf}} \in \{20, 50, 100\}$: Uncertainty confidence weight.

*Damping Guard*: If performance is `STABLE` or `IMPROVED`, high drift alone is dampened and capped at $\le 30.0$ (`LOW`).

### Severity Categorization
| Impact Score | Impact Level | Interpretation |
| :--- | :--- | :--- |
| $< 15$ | `NO_EVIDENCE` | No discernible performance shift; distribution shifts are benign |
| $15\text{--}35$ | `LOW` | Minor performance fluctuations within operational tolerances |
| $35\text{--}65$ | `MODERATE` | Observable degradation coinciding with distribution changes |
| $65\text{--}85$ | `HIGH` | Substantial performance decline across influential features |
| $\ge 85$ | `CRITICAL` | Severe operational failure; model decisions unreliable on current data |
| Sample $< 30$ | `INSUFFICIENT_EVIDENCE` | Inadequate statistical power |

---

## 12. Drift × Performance Analysis

The engine cross-references Phase 13 statistical findings with Phase 14 empirical results:
- **Low Drift + Stable Performance**: Normal operational state.
- **High Drift + Stable Performance**: Demonstrates model resilience to covariate shift.
- **High Drift + Degraded Performance**: Potential drift impact warranting diagnostic inspection.
- **Low Drift + Degraded Performance**: Indicates unmeasured localized shift, noise, or label error rather than global feature drift.

---

## 13. Feature Importance Association

Extracts model feature importances (Gini importance from tree ensembles or normalized coefficients from linear models) and joins them with Phase 13's top shifted features.
- Flags: `feature_drift_importance_overlap`
- Produces associative narrative: *"feature X was both highly influential in the evaluated model and exhibited statistical distribution shift."*

---

## 14. Robustness Indicator

Measures empirical model resilience under distribution shift ($0\text{--}100$):
$$\text{Robustness} = \max\left(0, \min\left(100, 100 - (\text{Degradation} \times 100) \times \left(1 + \frac{\text{Drift Score}}{100}\right)\right)\right)$$
- Score $\approx 100$: Model accuracy is impervious to dataset transitions.
- Score $< 50$: Model decision boundaries are brittle under data shift.

---

## 15. Recommendations Engine

Generates prioritized, non-causal action items:
- `P1 — FEATURE_INVESTIGATION`: Focus on high-importance shifted features before initiating full retraining.
- `P1 — TARGET_ALIGNMENT`: Re-examine target class priors if target drift is detected.
- `P2 — CONTROLLED_EVALUATION`: Benchmark retrained candidate against baseline before deployment.
- `P2 — MONITORING_PERSISTENCE`: Continue monitoring if performance is stable despite drift.

---

## 16. Database Schema

SQLite table `performance_reports` in `data/registry.db`:
```sql
CREATE TABLE IF NOT EXISTS performance_reports (
    report_id TEXT PRIMARY KEY,
    reference_version_id TEXT NOT NULL,
    current_version_id TEXT NOT NULL,
    experiment_id TEXT,
    drift_report_id TEXT,
    model_name TEXT NOT NULL,
    task_type TEXT NOT NULL,
    primary_metric TEXT NOT NULL,
    reference_metric REAL NOT NULL,
    current_metric REAL NOT NULL,
    metric_delta REAL NOT NULL,
    relative_delta_pct REAL NOT NULL,
    performance_status TEXT NOT NULL,
    impact_score REAL NOT NULL,
    impact_level TEXT NOT NULL,
    robustness_indicator REAL,
    drift_score REAL,
    drift_severity TEXT,
    created_at TEXT NOT NULL,
    report_data TEXT NOT NULL
);
```

---

## 17. API Endpoints

- `POST /api/monitoring/performance`: Run evaluation between versions or uploaded CSV files.
- `GET /api/monitoring/performance`: List historical performance reports with query filters.
- `GET /api/monitoring/performance/{report_id}`: Retrieve full report JSON.

---

## 18. CLI Commands

```bash
# Evaluate performance shift between two registered versions
python main.py monitor-performance --reference DS-0001 --current DS-0002 --experiment EXP-0001

# List historical performance runs
python main.py list-performance --limit 20

# Inspect specific report details
python main.py show-performance PM-0001
```

---

## 19. React UI

Integrated into the web platform as the **Model Performance** tab:
- Reference & Current version dropdown selectors.
- KPI summary cards (Metric Shift, Status Badge, Impact Score, Robustness Indicator, Associated Drift).
- Detailed metric comparison table with directionality and 95% Bootstrap CIs.
- Drift $\times$ Performance analytical interpretation card.
- Feature Drift $\times$ Model Feature Importance overlap list.
- Prioritized recommendations and statistical caveats.
- Historical reports log.

---

## 20. Limitations

1. **Association vs. Causation**: Observational distribution shifts cannot prove causal degradation without counterfactual or controlled intervention designs.
2. **Sample Size Constraints**: Evaluations on small test sets ($N < 30$) lack statistical power.
3. **Static Model Architecture**: Phase 14 tests existing model behavior; it does not perform automated architecture search or hyperparameter retraining.

---

## 21. Future Work

Phase 15 will explore automated model diagnostic remediation policies, controlled shadow retraining benchmarks, and continuous deployment gating.
