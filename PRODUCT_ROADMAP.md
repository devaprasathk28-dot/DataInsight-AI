# DataInsight AI — Product Evolution Roadmap

This document serves as the live progress ledger for transitioning DataInsight AI into a cohesive, reliable, industry-grade dataset intelligence, experimentation, model evaluation, and lifecycle management platform.

---

## Roadmap Overview & Status Matrix

| Priority | Feature Milestone | Status | Target Outcome |
| :--- | :--- | :---: | :--- |
| **P0** | **Unified Dataset-to-Model Workflow** | **IN PROGRESS** | Connect upload, quality analysis, cleaning recommendations, target selection, algorithm suitability, empirical experiments, model comparison, and explainability into one guided workflow. |
| **P1** | **Persistent Project & Experiment Workspace** | Planned | Unified workspace for datasets, versions, analysis runs, experiment configs, metrics, artifacts, and lineage. Resume & compare runs. |
| **P2** | **Advanced Experimentation** | Planned | Task-aware validation, baseline comparisons, fold-level metrics, uncertainty reporting, reproducibility, compute limits. |
| **P3** | **Explainability & Evidence Integration** | Planned | Connect feature importance, error analysis, leakage checks, data quality findings, and what-if interventions to each experiment. |
| **P4** | **Lifecycle & Monitoring Continuity** | Planned | Link registered models to baselines, data drift, performance degradation, alerts, and retraining plans with strict non-causal distinctions. |
| **P5** | **Product UX & Information Architecture** | Planned | Simplify navigation, standardized tables/charts, search/filters, contextual explanations, and understandable long-running jobs. |
| **P6** | **Operational Reliability & Security** | Planned | Background job handling, cancellation, progress reporting, bounded resource use, error handling, data isolation, recovery. |
| **P7** | **Deployment & Integration Readiness** | Planned | Model artifact export/import, stable API contracts, deployment packaging, reproducible demo data. Explicit authorization. |

---

## Detailed Milestone Execution

### P0 — Unified Dataset-to-Model Workflow
- [ ] **Step 1: Dataset Intake & Schema Inspection**: Upload supported formats or select registered version / demo fixture with 50-row bounded preview.
- [ ] **Step 2: Quality & Risk Assessment**: Automated 0–100 RF Quality Score across 8 dimensions, risk audit, and optional leakage scan.
- [ ] **Step 3: Target & Task Resolution**: Explicit manual target selection (never auto-assigned) with automated cardinality inspection & task confirmation.
- [ ] **Step 4: Cleaning Recommendations & What-If Simulation**: Actionable data doctor recommendations and interactive counterfactual simulation preview.
- [ ] **Step 5: Algorithm Suitability & Compatibility**: Task-aware candidate matching from Algorithm Registry with clear distinction between theoretical suitability and empirical evidence.
- [ ] **Step 6: Empirical Experiment Execution**: Multi-model cross-validation execution with user-controlled CV folds, metrics, and random seed.
- [ ] **Step 7: Validation Results & Model Comparison**: Leaderboard with fold-level metrics, uncertainty reporting (mean ± std), and practical tie detection.
- [ ] **Step 8: Explainability & Error Diagnostics**: Top model SHAP feature attributions, residual/confusion analysis, and documented limitations.
- [ ] **Step 9: Artifact & Lineage Commitment**: Provenance linking dataset version to benchmark ID and model governance registration.

---

## Progress Evidence & Verification Log

| Date | Phase / Priority | Checks Executed | Verification Result |
| :--- | :--- | :--- | :--- |
| 2026-10-17 | Phase H.1 Closeout | 16 Frontend tests, 364 Python tests, API Smoke test, Registry integrity | PASS_WITH_LIMITATIONS |
| 2026-10-17 | P0 Initialization | Roadmap initialized; P0 guided workflow design underway | Active |
