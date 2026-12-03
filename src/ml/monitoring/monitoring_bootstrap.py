"""
Phase 14: Deterministic Bootstrap Uncertainty Estimation.
Constructs empirical confidence intervals for metric differences across dataset distributions.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score
)

from src.ml.monitoring.monitoring_schema import MINIMUM_EVALUATION_SAMPLES


class MonitoringBootstrap:
    """Estimates sampling uncertainty around model performance differences via non-parametric bootstrap."""

    @classmethod
    def _compute_single_metric(
        cls,
        task_type: str,
        metric_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Computes a single metric for a bootstrap sample."""
        try:
            if task_type == "regression":
                if metric_name == "MAE":
                    return float(mean_absolute_error(y_true, y_pred))
                elif metric_name == "RMSE":
                    return float(root_mean_squared_error(y_true, y_pred))
                elif metric_name == "R2":
                    return float(r2_score(y_true, y_pred))
            elif task_type == "binary":
                if metric_name == "Accuracy":
                    return float(accuracy_score(y_true, y_pred))
                elif metric_name == "Precision":
                    return float(precision_score(y_true, y_pred, zero_division=0))
                elif metric_name == "Recall":
                    return float(recall_score(y_true, y_pred, zero_division=0))
                elif metric_name == "F1":
                    return float(f1_score(y_true, y_pred, zero_division=0))
            elif task_type == "multiclass":
                if metric_name == "Accuracy":
                    return float(accuracy_score(y_true, y_pred))
                elif metric_name in ["Macro F1", "F1"]:
                    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
                elif metric_name == "Weighted F1":
                    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
            elif task_type == "multilabel":
                if metric_name == "Micro F1":
                    return float(f1_score(y_true, y_pred, average="micro", zero_division=0))
                elif metric_name == "Macro F1":
                    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
                elif metric_name == "Hamming Loss":
                    return float(hamming_loss(y_true, y_pred))
                elif metric_name == "Jaccard Score":
                    return float(jaccard_score(y_true, y_pred, average="samples", zero_division=0))
        except Exception:
            pass
        return 0.0

    @classmethod
    def estimate_uncertainty(
        cls,
        task_type: str,
        metric_name: str,
        y_ref_true: np.ndarray,
        y_ref_pred: np.ndarray,
        y_cur_true: np.ndarray,
        y_cur_pred: np.ndarray,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Runs non-parametric bootstrap resampling to calculate empirical confidence intervals
        for the performance delta: Delta = Metric(Current) - Metric(Reference).
        """
        n_ref = len(y_ref_true)
        n_cur = len(y_cur_true)

        # Small sample size safeguard
        if n_ref < MINIMUM_EVALUATION_SAMPLES or n_cur < MINIMUM_EVALUATION_SAMPLES:
            return {
                "uncertainty_status": "INSUFFICIENT_EVIDENCE",
                "reason": f"Sample size (ref: {n_ref}, cur: {n_cur}) is below minimum threshold ({MINIMUM_EVALUATION_SAMPLES}).",
                "n_bootstrap": 0,
                "confidence_interval": None,
                "confidence_level": confidence_level,
                "is_significant": False
            }

        rng = np.random.RandomState(random_seed)
        deltas = []

        alpha = 1.0 - confidence_level
        lower_pct = (alpha / 2.0) * 100.0
        upper_pct = (1.0 - alpha / 2.0) * 100.0

        for _ in range(n_bootstrap):
            idx_ref = rng.choice(n_ref, size=n_ref, replace=True)
            idx_cur = rng.choice(n_cur, size=n_cur, replace=True)

            ref_score = cls._compute_single_metric(
                task_type, metric_name, y_ref_true[idx_ref], y_ref_pred[idx_ref]
            )
            cur_score = cls._compute_single_metric(
                task_type, metric_name, y_cur_true[idx_cur], y_cur_pred[idx_cur]
            )
            deltas.append(cur_score - ref_score)

        deltas_arr = np.array(deltas)
        ci_lower = float(np.percentile(deltas_arr, lower_pct))
        ci_upper = float(np.percentile(deltas_arr, upper_pct))
        median_delta = float(np.median(deltas_arr))

        # Statistical significance: 0 is outside the confidence interval
        is_significant = bool((ci_lower > 0.0) or (ci_upper < 0.0))

        return {
            "uncertainty_status": "COMPUTED",
            "statistical_method": "Non-parametric two-sample bootstrap percentile interval",
            "n_bootstrap": n_bootstrap,
            "confidence_level": confidence_level,
            "random_seed": random_seed,
            "median_delta": round(median_delta, 4),
            "confidence_interval": [round(ci_lower, 4), round(ci_upper, 4)],
            "is_significant": is_significant
        }
