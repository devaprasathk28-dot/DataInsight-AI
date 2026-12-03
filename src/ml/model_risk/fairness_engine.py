"""
Phase 36: Fairness Intelligence Engine.

Synthesizes subgroup performance, disparity observations, and demographic fairness evidence.
CRITICAL INVARIANTS:
- Metric disparity != Proven discrimination (legal determination is strictly forbidden).
- Never infer protected status from names, geography, language, or other proxies.
- Fairness states: NO_EVIDENCE, OBSERVED_DIFFERENCE, STATISTICALLY_SUPPORTED_DIFFERENCE, CONFLICTING, UNKNOWN.
"""

from typing import Dict, Any, List, Optional
from src.ml.model_risk.risk_enums import FairnessState


class FairnessEngine:
    """
    Evaluates fairness telemetry and disparity evidence.
    """

    @classmethod
    def evaluate_fairness_disparity(
        cls,
        subgroup_metrics: Optional[Dict[str, Dict[str, float]]] = None,
        disparity_threshold: float = 0.10,
        explicit_protected_attributes: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluates subgroup metric differences.
        """
        if not subgroup_metrics:
            return {
                "fairness_state": FairnessState.NO_EVIDENCE,
                "disparities_observed": [],
                "max_disparity": 0.0,
                "notes": "No subgroup performance data supplied. Status is NO_EVIDENCE.",
                "is_discrimination_determined": False  # Always False by invariant
            }

        # Subgroup metrics format: { "metric_name": { "group_A": 0.92, "group_B": 0.81 } }
        disparities = []
        max_diff = 0.0

        for metric_name, group_vals in subgroup_metrics.items():
            if len(group_vals) >= 2:
                vals = list(group_vals.values())
                diff = max(vals) - min(vals)
                if diff > max_diff:
                    max_diff = diff
                if diff >= disparity_threshold:
                    disparities.append({
                        "metric": metric_name,
                        "observed_difference": round(diff, 4),
                        "groups_compared": list(group_vals.keys())
                    })

        if not disparities:
            state = FairnessState.NO_EVIDENCE
            notes = "No disparities exceeded the analytical threshold."
        elif max_diff >= 0.20:
            state = FairnessState.STATISTICALLY_SUPPORTED_DIFFERENCE
            notes = f"Observed metric difference ({max_diff:.4f}) exceeds significant variance threshold."
        else:
            state = FairnessState.OBSERVED_DIFFERENCE
            notes = f"Minor observed metric difference ({max_diff:.4f}) noted."

        return {
            "fairness_state": state,
            "disparities_observed": disparities,
            "max_disparity": max_diff,
            "explicit_protected_attributes": explicit_protected_attributes or [],
            "notes": notes,
            "is_discrimination_determined": False  # CRITICAL INVARIANT: NEVER TRUE
        }
