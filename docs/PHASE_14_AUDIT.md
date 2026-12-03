# Phase 14 Audit Report — Empirical Model Performance Monitoring & Drift Impact Engine

**Audit Date:** 2026-09-14  
**Audited Subsystem:** Empirical Model Performance Monitoring & Drift Impact Engine  
**Project:** DataInsight AI  
**Status Gate:** **`READY_FOR_PHASE_15`**

---

## 1. Implementation Summary
Phase 14 delivers an empirical model performance monitoring and drift impact engine that evaluates whether statistical distribution shifts between dataset versions (`DS-XXXX` $\to$ `DS-YYYY`) actually degraded machine learning model performance. Core modules implemented in `src/ml/monitoring/` and `src/services/performance_monitoring_service.py` integrate with Phase 12 Dataset Versioning, Phase 13 Drift Monitoring, and Phase 10 Experiment Lab.

## 2. Evaluation Protocol
The system enforces an out-of-distribution evaluation shift protocol:
- Preprocessing pipelines (`LabelEncoder`, `SimpleImputer`, `StandardScaler`) and candidate models are fitted strictly on the Reference training fold (`test_size=0.2`, `random_seed=42`).
- The Reference model is evaluated on the Reference test fold to record baseline metrics.
- The Current dataset is transformed using the reference-fitted preprocessors without refitting, and evaluated with the identical reference model.
- Retraining is not triggered merely to compare performance.

## 3. Model Compatibility
Compatibility is verified across 4 criteria: task equality, target column presence, feature schema completeness, and target class domain preservation. Incompatible comparisons return `INCOMPATIBLE_COMPARISON` with diagnostic reasons rather than manufacturing invalid metrics.

## 4. Regression Monitoring
Supported metrics: MAE, RMSE, R² (primary), MAPE. Metric directions are strictly enforced (lower is better for MAE/RMSE/MAPE, higher is better for R²).

## 5. Binary Monitoring
Supported metrics: Accuracy, Precision, Recall, F1 (primary), ROC-AUC, PR-AUC. Direction: higher is better.

## 6. Multiclass Monitoring
Supported metrics: Accuracy, Macro F1 (primary), Weighted F1, Macro Precision, Macro Recall, plus per-class F1 comparisons to flag minority class deterioration.

## 7. Multilabel Monitoring
Supported metrics: Micro F1 (primary), Macro F1, Weighted F1, Hamming Loss (lower is better), Jaccard Score, Subset Accuracy, plus per-label F1 breakdowns.

## 8. Statistical Uncertainty
Non-parametric percentile bootstrap confidence intervals (95% CI, default 1000 iterations, fixed random seed) are computed around metric differences to prevent overreacting to sampling variance.

## 9. Drift Integration
Joins directly with Phase 13 `DriftReport` from SQLite `data/registry.db` (or computes on the fly if unrecorded), incorporating drift scores and severity without redundant recomputations.

## 10. Impact Assessment
Employs a 5-component weighted composite score ($0\text{--}100$):
- Performance Change: 50%
- Drift Evidence: 20%
- Target Drift: 10%
- Feature Overlap: 10%
- Statistical Confidence: 10%
Dampens impact to $\le 30$ (`LOW`) when performance remains stable despite high drift.

## 11. Feature Association
Computes `feature_drift_importance_overlap` between top model features and shifted features, producing non-causal associative narratives.

## 12. Robustness Indicator
Quantifies empirical resilience under distribution shift ($0\text{--}100$), awarding high scores when performance remains stable despite substantial covariate shift.

## 13. Registry
Persists complete JSON reports in `data/registry.db` under table `performance_reports` with sequential IDs (`PM-0001`, `PM-0002`).

## 14. Lineage
Records `EVALUATED_PERFORMANCE` and `MONITORED_IN_PERFORMANCE` links in `lineage_links` connecting dataset versions, experiments, and performance reports.

## 15. API
Exposes `POST /api/monitoring/performance`, `GET /api/monitoring/performance`, and `GET /api/monitoring/performance/{report_id}` in `src/api.py`.

## 16. CLI
Provides 3 subcommands in `main.py`: `monitor-performance`, `list-performance`, and `show-performance` with full ASCII table outputs.

## 17. React
Integrated in `frontend/src/App.jsx` under the **Model Performance** tab with execution controls, 5 KPI cards, metric comparison table, bootstrap CIs, join cards, overlap cards, recommendations, and history log.

## 18. Privacy
Strictly avoids persisting raw individual prediction arrays, raw targets, or raw row vectors in SQLite. Only aggregate metrics, deltas, and configuration summaries are stored.

## 19. Backward Compatibility
All existing pipelines (Profiling, Readiness, Explainability, Doctor, What-If, Experiments, Leakage, Versioning, Drift) continue functioning with 100% test pass rate.

## 20. Tests
24 dedicated tests implemented in `tests/test_performance_monitoring.py`. 100% pass rate. Total test suite expanded to 139 tests.

## 21. Build
React production bundle built with Vite (`npm run build`) in 925ms with 0 errors.

## 22. Known Limitations
- Observational distribution shifts do not prove causality without counterfactual designs.
- Small evaluation samples ($N < 30$) trigger `INSUFFICIENT_EVIDENCE`.

## 23. Technical Debt
None. Schemas, enums, evaluators, and services follow canonical patterns with 0 regressions.

## 24. Phase 15 Readiness
Final status: **`READY_FOR_PHASE_15`**
