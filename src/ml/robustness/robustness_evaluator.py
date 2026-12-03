"""
Phase 15: Robustness Evaluator & Degradation Calculator.
Computes direction-aware degradation, normalized degradation, paired bootstrap uncertainty,
and empirical feature sensitivity rankings.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score
)

from src.ml.monitoring.monitoring_schema import (
    METRIC_DIRECTIONS, MetricDirection
)
from src.ml.robustness.robustness_schema import (
    RobustnessStatus, THRESHOLD_ROBUST_MAX, THRESHOLD_SLIGHT_MAX,
    THRESHOLD_MODERATE_MAX, THRESHOLD_HIGH_MAX, MINIMUM_EVALUATION_SAMPLES
)


class RobustnessEvaluator:
    """Evaluates performance shifts and derives degradation metrics."""

    @classmethod
    def calculate_degradation(
        cls,
        baseline_val: float,
        stressed_val: float,
        metric_name: str
    ) -> Dict[str, Any]:
        """
        Calculates direction-aware degradation and assigns prototype benchmark status.
        For HIGHER_IS_BETTER metrics: degradation is positive when stressed < baseline.
        For LOWER_IS_BETTER metrics: degradation is positive when stressed > baseline.
        """
        direction = METRIC_DIRECTIONS.get(metric_name, MetricDirection.HIGHER_IS_BETTER)
        abs_delta = round(stressed_val - baseline_val, 4)

        denom = abs(baseline_val) if abs(baseline_val) > 1e-5 else 1e-4

        if direction == MetricDirection.HIGHER_IS_BETTER:
            # Degradation occurs when stressed < baseline
            raw_drop = baseline_val - stressed_val
            rel_degradation_pct = round((raw_drop / denom) * 100.0, 2)
            is_improved = abs_delta >= 0.01
        else:
            # Degradation occurs when error increases: stressed > baseline
            raw_drop = stressed_val - baseline_val
            rel_degradation_pct = round((raw_drop / denom) * 100.0, 2)
            is_improved = abs_delta <= -0.01

        # Normalized degradation: 0 = untouched/improved, 100 = full degradation / doubled error
        normalized_degradation = max(0.0, min(100.0, rel_degradation_pct))

        # Determine status
        if is_improved and rel_degradation_pct <= -1.0:
            status = RobustnessStatus.IMPROVED
        elif normalized_degradation <= THRESHOLD_ROBUST_MAX:
            status = RobustnessStatus.ROBUST
        elif normalized_degradation <= THRESHOLD_SLIGHT_MAX:
            status = RobustnessStatus.SLIGHT_DEGRADATION
        elif normalized_degradation <= THRESHOLD_MODERATE_MAX:
            status = RobustnessStatus.MODERATE_DEGRADATION
        elif normalized_degradation <= THRESHOLD_HIGH_MAX:
            status = RobustnessStatus.HIGH_DEGRADATION
        else:
            status = RobustnessStatus.SEVERE_DEGRADATION

        return {
            "metric_name": metric_name,
            "direction": direction.value,
            "baseline_value": round(float(baseline_val), 4),
            "stressed_value": round(float(stressed_val), 4),
            "absolute_delta": abs_delta,
            "relative_degradation_pct": rel_degradation_pct,
            "normalized_degradation": round(normalized_degradation, 2),
            "status": status.value
        }

    @classmethod
    def compute_metric_single(
        cls,
        task_type: str,
        metric_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Calculates a single scalar metric for evaluation or bootstrap resample."""
        try:
            if task_type == "regression":
                if metric_name == "R2":
                    return float(r2_score(y_true, y_pred))
                elif metric_name == "MAE":
                    return float(mean_absolute_error(y_true, y_pred))
                elif metric_name == "RMSE":
                    return float(root_mean_squared_error(y_true, y_pred))
            elif task_type == "binary":
                if metric_name == "F1":
                    return float(f1_score(y_true, y_pred, zero_division=0))
                elif metric_name == "Accuracy":
                    return float(accuracy_score(y_true, y_pred))
                elif metric_name == "Precision":
                    return float(precision_score(y_true, y_pred, zero_division=0))
                elif metric_name == "Recall":
                    return float(recall_score(y_true, y_pred, zero_division=0))
            elif task_type == "multiclass":
                if metric_name in ["Macro F1", "F1"]:
                    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
                elif metric_name == "Accuracy":
                    return float(accuracy_score(y_true, y_pred))
                elif metric_name == "Weighted F1":
                    return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
            elif task_type == "multilabel":
                if metric_name in ["Micro F1", "F1"]:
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
    def estimate_paired_uncertainty(
        cls,
        task_type: str,
        metric_name: str,
        y_true: np.ndarray,
        y_baseline_pred: np.ndarray,
        y_stressed_pred: np.ndarray,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """
        Calculates empirical confidence intervals using bootstrap resampling for the
        performance delta: Delta = Metric(Stressed) - Metric(Baseline).

        Resampling Methodology:
        - When baseline and stressed evaluation sets have identical row counts (N == M, e.g.
          missingness, outliers, distribution shift, noise, category shift):
          Performs strict paired bootstrap resampling by drawing common row indices
          (idx = rng.choice(n, size=n, replace=True)) and recomputing both metrics on the
          exact same resampled observation subset before taking the difference.
        - When evaluation sets have different sample sizes (M != N, e.g. class imbalance stress
          where minority class observations are subsampled):
          Performs a two-sample bootstrap resampling baseline (idx_base) and stressed (idx_str)
          independently before computing the difference.
        """
        n = len(y_true)
        if n < MINIMUM_EVALUATION_SAMPLES or len(y_stressed_pred) < MINIMUM_EVALUATION_SAMPLES:
            return {
                "uncertainty_status": RobustnessStatus.INSUFFICIENT_EVIDENCE.value,
                "reason": f"Sample size ({n}) is below minimum threshold ({MINIMUM_EVALUATION_SAMPLES}).",
                "n_bootstrap": 0,
                "confidence_interval": None,
                "confidence_level": confidence_level,
                "is_significant": False
            }

        # If length differs (e.g. class imbalance subsampling), perform 2-sample bootstrap
        if len(y_stressed_pred) != n:
            rng = np.random.RandomState(random_seed)
            deltas = []
            m = len(y_stressed_pred)
            for _ in range(n_bootstrap):
                idx_base = rng.choice(n, size=n, replace=True)
                idx_str = rng.choice(m, size=m, replace=True)
                m_base = cls.compute_metric_single(task_type, metric_name, y_true[idx_base], y_baseline_pred[idx_base])
                m_str = cls.compute_metric_single(task_type, metric_name, y_true[idx_str] if m == n else y_true[:m][idx_str], y_stressed_pred[idx_str])
                deltas.append(m_str - m_base)
        else:
            rng = np.random.RandomState(random_seed)
            deltas = []
            for _ in range(n_bootstrap):
                idx = rng.choice(n, size=n, replace=True)
                m_base = cls.compute_metric_single(task_type, metric_name, y_true[idx], y_baseline_pred[idx])
                m_str = cls.compute_metric_single(task_type, metric_name, y_true[idx], y_stressed_pred[idx])
                deltas.append(m_str - m_base)

        alpha = 1.0 - confidence_level
        lower_pct = (alpha / 2.0) * 100.0
        upper_pct = (1.0 - alpha / 2.0) * 100.0

        ci_lower = round(float(np.percentile(deltas, lower_pct)), 4)
        ci_upper = round(float(np.percentile(deltas, upper_pct)), 4)
        is_significant = (ci_lower > 0 and ci_upper > 0) or (ci_lower < 0 and ci_upper < 0)

        return {
            "uncertainty_status": "ESTIMATED",
            "n_bootstrap": n_bootstrap,
            "confidence_level": confidence_level,
            "confidence_interval": [ci_lower, ci_upper],
            "is_significant": is_significant,
            "mean_delta_bootstrap": round(float(np.mean(deltas)), 4)
        }
