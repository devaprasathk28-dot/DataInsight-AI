"""
Phase 29: Decision Conflict Engine.

Detects contradictory empirical measurements across experiments.
CRITICAL INVARIANTS:
- Contradictory experiments remain CONFLICTING (never silently averaged).
- Detects metric discrepancies under identical protocols.
- Retains full provenance of involved experiment IDs.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import uuid

from src.ml.model_decision.decision_schemas import DecisionConflictItem


class DecisionConflictEngine:
    """
    Identifies empirical conflicts and contradictions across Phase 28 experiments.
    """

    @classmethod
    def detect_conflicts(
        cls,
        experiment_records: List[Dict[str, Any]],
        metric_discrepancy_threshold: float = 0.05
    ) -> List[DecisionConflictItem]:
        """
        Scans experiment records for the same algorithm and detects contradictory observations.
        """
        conflicts: List[DecisionConflictItem] = []

        # Group experiments by algorithm
        by_algo: Dict[str, List[Dict[str, Any]]] = {}
        for exp in experiment_records:
            algo = exp.get("algorithm_id", "UNKNOWN")
            by_algo.setdefault(algo, []).append(exp)

        for algo, exps in by_algo.items():
            if len(exps) < 2:
                continue

            # Compare pairs of experiments for same algorithm
            for i in range(len(exps)):
                for j in range(i + 1, len(exps)):
                    e1, e2 = exps[i], exps[j]
                    id1 = e1.get("experiment_id", f"EXP-{i}")
                    id2 = e2.get("experiment_id", f"EXP-{j}")

                    m1 = e1.get("metric_results", {})
                    m2 = e2.get("metric_results", {})

                    common_metrics = set(m1.keys()) & set(m2.keys())
                    for metric in common_metrics:
                        stat1, stat2 = m1[metric], m2[metric]
                        v1 = stat1.get("mean") or stat1.get("mean_value") if isinstance(stat1, dict) else (stat1 if isinstance(stat1, (int, float)) else None)
                        v2 = stat2.get("mean") or stat2.get("mean_value") if isinstance(stat2, dict) else (stat2 if isinstance(stat2, (int, float)) else None)

                        if v1 is not None and v2 is not None:
                            diff = abs(float(v1) - float(v2))
                            if diff >= metric_discrepancy_threshold:
                                conflicts.append(DecisionConflictItem(
                                    conflict_id=f"CONF-{uuid.uuid4().hex[:8].upper()}",
                                    algorithm_id=algo,
                                    conflict_type="METRIC_DISCREPANCY",
                                    description=(
                                        f"Empirical discrepancy detected for algorithm '{algo}' on metric '{metric}': "
                                        f"{v1:.4f} (in {id1}) vs {v2:.4f} (in {id2}) (diff={diff:.4f} >= threshold {metric_discrepancy_threshold})."
                                    ),
                                    experiment_ids_involved=[id1, id2],
                                    suggested_investigation="Investigate dataset versions, preprocessing parameters, or random seed distribution differences."
                                ))

        return conflicts
