"""
Phase 29: Uncertainty Synthesis Engine.

Consumes and synthesizes empirical uncertainty intervals across folds and runs.
CRITICAL INVARIANTS:
- Missing uncertainty remains UNKNOWN (never converted to 0 or certainty).
- Distinguishes overlapping uncertainty intervals from statistically separated differences.
- Uncertainty never converts into arbitrary superiority claims.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import uuid

from src.ml.model_decision.decision_enums import DifferenceStatus
from src.ml.model_decision.decision_schemas import UncertaintySummaryItem


class UncertaintySynthesisEngine:
    """
    Synthesizes empirical uncertainty intervals and evaluates interval overlap.
    """

    @classmethod
    def synthesize_uncertainty(
        cls,
        algorithm_id: str,
        metric_name: str,
        experiment_records: List[Dict[str, Any]],
        confidence_level: float = 0.95
    ) -> UncertaintySummaryItem:
        """
        Synthesizes confidence intervals and fold ranges for an algorithm and metric.
        """
        source_exp_ids: List[str] = []
        point_est: Optional[float] = None
        ci_lower: Optional[float] = None
        ci_upper: Optional[float] = None
        fold_vals: List[float] = []
        method = "BOOTSTRAP_CI"

        for exp in experiment_records:
            if exp.get("algorithm_id") != algorithm_id:
                continue
            
            exp_id = exp.get("experiment_id", "")
            if exp_id and exp_id not in source_exp_ids:
                source_exp_ids.append(exp_id)

            # Check uncertainty from experiment record
            unc_dict = exp.get("uncertainty_estimates", {}).get(metric_name)
            if unc_dict and isinstance(unc_dict, dict):
                ci_lower = unc_dict.get("ci_lower")
                ci_upper = unc_dict.get("ci_upper")
                point_est = unc_dict.get("point_estimate")
                method = unc_dict.get("method", "BOOTSTRAP_CI")

            # Collect fold values if available
            for fold in exp.get("folds", []):
                fm = fold.get("metrics") or fold.get("validation_scores", {})
                if metric_name in fm and fm[metric_name] is not None:
                    fold_vals.append(float(fm[metric_name]))

        # If CI not explicitly provided but folds exist, compute non-parametric bootstrap / fold CI
        if (ci_lower is None or ci_upper is None) and len(fold_vals) >= 2:
            arr = np.array(fold_vals, dtype=float)
            point_est = float(np.mean(arr))
            alpha = (1.0 - confidence_level) / 2.0
            ci_lower = float(np.percentile(arr, alpha * 100))
            ci_upper = float(np.percentile(arr, (1.0 - alpha) * 100))
            method = "FOLD_PERCENTILE"

        is_unknown = (ci_lower is None or ci_upper is None)
        fold_range = [float(np.min(fold_vals)), float(np.max(fold_vals))] if fold_vals else None

        return UncertaintySummaryItem(
            uncertainty_id=f"UNC-{uuid.uuid4().hex[:8].upper()}",
            algorithm_id=algorithm_id,
            metric_name=metric_name,
            point_estimate=point_est,
            confidence_interval_lower=ci_lower,
            confidence_interval_upper=ci_upper,
            confidence_level=confidence_level,
            uncertainty_method=method if not is_unknown else "NONE",
            fold_range=fold_range,
            is_unknown=is_unknown,
            source_experiment_ids=source_exp_ids
        )

    @classmethod
    def evaluate_difference_status(
        cls,
        unc_a: UncertaintySummaryItem,
        unc_b: UncertaintySummaryItem
    ) -> Tuple[DifferenceStatus, str]:
        """
        Determines whether two confidence intervals overlap or show separated difference.
        """
        if unc_a.is_unknown or unc_b.is_unknown:
            return DifferenceStatus.INSUFFICIENT_EVIDENCE, "One or both algorithms lack measured uncertainty."

        low_a, high_a = unc_a.confidence_interval_lower, unc_a.confidence_interval_upper
        low_b, high_b = unc_b.confidence_interval_lower, unc_b.confidence_interval_upper

        if low_a is None or high_a is None or low_b is None or high_b is None:
            return DifferenceStatus.INSUFFICIENT_EVIDENCE, "Incomplete interval bounds."

        # Check overlap
        overlap = not (high_a < low_b or high_b < low_a)
        if overlap:
            return (
                DifferenceStatus.UNCERTAINTY_OVERLAP,
                f"Confidence intervals [{low_a:.4f}, {high_a:.4f}] and [{low_b:.4f}, {high_b:.4f}] overlap at {unc_a.confidence_level*100:.0f}% confidence."
            )
        else:
            return (
                DifferenceStatus.OBSERVED_DIFFERENCE,
                f"Confidence intervals [{low_a:.4f}, {high_a:.4f}] and [{low_b:.4f}, {high_b:.4f}] do not overlap."
            )
