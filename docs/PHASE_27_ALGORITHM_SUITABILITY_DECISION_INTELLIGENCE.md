# PHASE 27 — ALGORITHM SUITABILITY & DECISION INTELLIGENCE

## 1. Architectural Overview & Conceptual Separation

Phase 27 introduces the first explicit **Decision Intelligence** layer for DataInsight AI. Its foundational purpose is to transform evidence-backed three-way compatibility findings from Phase 26 into a transparent, explainable, criteria-driven suitability analysis—**without confusing suitability with predicted model performance**.

```
Problem (P19) ──> Data Requirements (P20) ──> Discovery (P21) ──> Verification (P22) ──> Matching (P23) ──> Bundles (P24)
                                                                                                                   │
                                                                   Algorithm Capability Registry (P25) ────────────┘
                                                                                   │
                                                      Three-Way Compatibility (P26)
                                                                                   │
                                                  Explicit Decision Criteria Profile
                                                                                   ↓
                                         Phase 27 Algorithm Suitability & Decision Intelligence
                                         ┌────────────────────────────────────────────────────┐
                                         │  - Multi-Criteria Deterministic Evaluators         │
                                         │  - Hard Constraint Precedence Engine               │
                                         │  - UNKNOWN & Conflict Epistemic Propagation        │
                                         │  - Multi-Criteria Trade-Off Generator              │
                                         │  - Traceable Decision Evidence Graph               │
                                         │  - SHA-256 Immutable Snapshot Verification         │
                                         └────────────────────────────────────────────────────┘
```

### Critical Invariants:
1. **Capability ≠ Compatibility ≠ Suitability ≠ Performance ≠ Recommendation ≠ Selection**
   - **Capability (Phase 25):** What the algorithm is documented as capable of doing.
   - **Compatibility (Phase 26):** Whether the problem, verified dataset, and algorithm form a feasible contract without task or domain mismatch.
   - **Suitability (Phase 27):** How candidate algorithms align with explicit user constraints and preferences.
   - **Performance (Future Empirical Layers):** Only known via actual empirical execution, training, and benchmarking.
   - **Recommendation / Selection:** Remains user-controlled; the system provides structured decision support summaries without single-score collapse or leaderboard rankings.
2. **Zero Hidden Weights & Zero Synthetic Performance Scores:**
   - No arbitrary weightings (e.g. 50% accuracy, 20% latency, 30% interpretability).
   - Prohibited fields: `predicted_accuracy`, `predicted_f1`, `predicted_auc`, `predicted_rmse`, `predicted_latency`, `suitability_score`, `rank`, `winner`.

---

## 2. Decision Criteria Model & Controlled Vocabularies

### 2.1 Criteria Types and Priorities
Every criterion in a `DecisionCriteriaProfile` is explicit:
- **Priority:** `REQUIRED`, `HIGH`, `MEDIUM`, `LOW`, `NOT_SPECIFIED`
- **Direction:** `REQUIRED`, `PREFERRED`, `AVOID`, `NEUTRAL`
- **Hard Constraint:** `true` / `false`
- **User Defined:** `true` / `false`

### 2.2 Standard Criteria Catalog (22 Built-in Criteria)
1. `interpretability`: Intrinsic white-box interpretability.
2. `computational_cost`: General compute profile.
3. `deployment_constraints`: Production serving & runtime readiness.
4. `probability_output`: Ability to output class probabilities (`predict_proba`).
5. `calibration_support`: Verified post-hoc calibration methods (Platt, isotonic).
6. `missing_value_handling`: Native missing value handling vs mandatory imputation.
7. `categorical_feature_handling`: Native categorical support vs one-hot/target encoding.
8. `scaling_requirements`: Invariant to scaling vs mandatory standardization.
9. `training_complexity`: Asymptotic training time and memory complexity.
10. `inference_complexity`: Asymptotic and empirical per-sample inference latency.
11. `temporal_support`: Native time-series auto-correlation or sequential modeling.
12. `spatial_support`: Native spatial coordinate or topology modeling.
13. `multiclass_support`: Direct native vs reduction-based multiclass classification.
14. `multilabel_support`: Native vs binary relevance multilabel classification.
15. `multioutput_support`: Simultaneous multiple target column prediction.
16. `explainability`: Post-hoc explainability framework compatibility (TreeSHAP, KernelSHAP, LIME).
17. `robustness`: Stability against outliers, covariate shifts, and leverage points.
18. `implementation_availability`: Availability of production-grade implementations.
19. `licensing`: Commercial friendly (MIT, Apache, BSD) vs copyleft (GPL) vs proprietary.
20. `operational_constraints`: Memory ceilings, disk footprints, environment bounds.
21. `latency_requirements`: Strict SLA threshold (e.g. `<= 50ms`).
22. `memory_constraints`: Strict RAM limits for model loading and batch inference.

---

## 3. Suitability States & Precedence Logic

### 3.1 Controlled Alignment States
- `HIGH_ALIGNMENT`: Candidate satisfies $\ge 80\%$ of explicit criteria with no unmet hard constraints, no required unknowns, and no conflicts.
- `MODERATE_ALIGNMENT`: Candidate satisfies $50\% \le \text{ratio} < 80\%$ of criteria.
- `LOW_ALIGNMENT`: Candidate satisfies $< 50\%$ of criteria.
- `CONDITIONAL_ALIGNMENT`: Upstream Phase 26 compatibility is conditional and requires prerequisite resolution.
- `INSUFFICIENT_EVIDENCE`: A required criterion or property is `UNKNOWN` in evidence sources.
- `INCOMPATIBLE`: Upstream Phase 26 analysis is incompatible OR an explicit hard constraint is unmet.
- `CONFLICTING`: Conflicting evidence sources exist for required properties without verified resolution.
- `NOT_EVALUATED`: No criteria provided or evaluated.

### 3.2 Hard Constraint Precedence
```
Upstream Phase 26 = INCOMPATIBLE ──────────────> Overall = INCOMPATIBLE
Unmet Hard Constraint = NOT_SATISFIED ─────────> Overall = INCOMPATIBLE
Conflicting Evidence = CONFLICTING ─────────────> Overall = CONFLICTING
Required Criterion Evidence = UNKNOWN ──────────> Overall = INSUFFICIENT_EVIDENCE
Upstream Phase 26 = CONDITIONAL ────────────────> Overall = CONDITIONAL_ALIGNMENT
```

---

## 4. Multi-Criteria Trade-Off Engine

Rather than collapsing multidimensional criteria into an opaque single score or leaderboard ranking, the `TradeoffEngine` identifies pairwise trade-offs across candidate algorithms:

```python
# Example: Pairwise Trade-off Record
{
    "tradeoff_id": "TOFF-0001",
    "decision_id": "DEC-2026-001",
    "algorithm_a": "ALG-SKLEARN-RANDOM-FOREST",
    "algorithm_b": "ALG-SKLEARN-LOGISTIC-REGRESSION",
    "criterion_a": "missing_value_handling",
    "criterion_b": "interpretability",
    "alignment_a_crit_a": "SATISFIED",
    "alignment_a_crit_b": "PARTIALLY_SATISFIED",
    "alignment_b_crit_a": "NOT_SATISFIED",
    "alignment_b_crit_b": "SATISFIED",
    "explanation": "Random Forest satisfies missing_value_handling natively but has partial interpretability, whereas Logistic Regression has directly supported interpretability but requires missing value imputation."
}
```

---

## 5. Traceable Decision Evidence Graph & Immutability

Every decision produces a complete Directed Acyclic Evidence Graph (`DecisionEvidenceGraph`):
```
Problem (prob:P) ──> Compatibility (pda:PDA-01) <── Algorithm (algo:RF)
                            │                               │
Dataset (ds:DS) ────────────┘                               ↓
                                              Suitability Evaluation (seval:01) <── Criterion (crit:C1)
                                                            │
                                                            ↓
                                              Decision Support (summary:RF)
```
Every record is hashed into a SHA-256 snapshot ID (`DEC-SNAP-XXXXXXXX`), ensuring verifiable and reproducible decisions.

---

## 6. REST API & CLI Specifications

### 6.1 REST Endpoints (15 Canonical + Aliases)
- `GET /api/algorithm-decision` (alias: `/api/ad`)
- `GET /api/algorithm-decision/{decision_id}` (alias: `/api/ad/{decision_id}`)
- `GET /api/algorithm-decision/{decision_id}/criteria`
- `GET /api/algorithm-decision/{decision_id}/evaluations` (supports optional `?algorithm_id=`)
- `GET /api/algorithm-decision/{decision_id}/tradeoffs`
- `GET /api/algorithm-decision/{decision_id}/evidence`
- `GET /api/algorithm-decision/{decision_id}/conflicts`
- `GET /api/algorithm-decision/{decision_id}/unresolved`
- `GET /api/algorithm-decision/{decision_id}/snapshot`
- `POST /api/algorithm-decision/create`
- `POST /api/algorithm-decision/evaluate`
- `POST /api/algorithm-decision/refresh`
- `GET /api/algorithm-decision/statuses`
- `GET /api/algorithm-decision/criteria/types`
- `GET /api/algorithm-decision/search` (unranked filter)

### 6.2 CLI Subcommands (12 Commands in `main.py`)
- `decision-list [--json]`
- `decision-show <decision_id> [--json]`
- `decision-create --problem <p> --dataset <d> --algorithms <a1,a2> --criteria <file|json> [--json]`
- `decision-evaluate --problem <p> --dataset <d> --algorithms <a1,a2> --criteria <file|json> [--json]`
- `decision-criteria <decision_id> [--json]`
- `decision-evaluations <decision_id> [--algorithm <algo>] [--json]`
- `decision-tradeoffs <decision_id> [--json]`
- `decision-evidence <decision_id> [--json]`
- `decision-conflicts <decision_id> [--json]`
- `decision-unresolved <decision_id> [--json]`
- `decision-snapshot <decision_id> [--json]`
- `decision-refresh <decision_id> [--json]`

---

## 7. Verification & Acceptance

- **Phase 27 Dedicated Tests:** 146/146 PASS
- **Adversarial Cases:** 10/10 PASS
- **Phase 19–27 Regression Suite:** 930+ tests PASS
- **Frontend Build (`npm run build`):** PASS (0 errors, 1.33s)
- **Status:** APPROVED & READY FOR PHASE 28
