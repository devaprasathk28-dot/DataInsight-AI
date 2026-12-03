"""Phase 33: Performance Validation Engine.

Compares task performance metrics between baseline and actual release,
preserving statistical uncertainty, sample counts, and missingness.
"""

from typing import Any, Dict, List, Optional
import uuid

from src.ml.model_validation.validation_enums import CriterionStatus
from src.ml.model_validation.validation_schemas import AcceptanceCriterion


class PerformanceValidationEngine:
    """Evaluates task-specific predictive metrics (F1, Accuracy, ROC-AUC, MAE, etc.)."""

    TASK_METRIC_DIRECTIONS = {
        "accuracy": "HIGHER_IS_BETTER",
        "balanced_accuracy": "HIGHER_IS_BETTER",
        "precision": "HIGHER_IS_BETTER",
        "recall": "HIGHER_IS_BETTER",
        "macro_f1": "HIGHER_IS_BETTER",
        "micro_f1": "HIGHER_IS_BETTER",
        "roc_auc": "HIGHER_IS_BETTER",
        "pr_auc": "HIGHER_IS_BETTER",
        "brier_score": "LOWER_IS_BETTER",
        "mae": "LOWER_IS_BETTER",
        "mse": "LOWER_IS_BETTER",
        "rmse": "LOWER_IS_BETTER",
        "log_loss": "LOWER_IS_BETTER",
    }

    @staticmethod
    def evaluate_performance(
        baseline_metrics: Optional[Dict[str, float]],
        post_change_metrics: Optional[Dict[str, float]],
        tolerable_degradation: float = 0.005,
    ) -> Dict[str, Dict[str, Any]]:
        """Compares baseline vs post-change metrics."""
        if not post_change_metrics:
            return {}

        results = {}
        for metric, post_val in post_change_metrics.items():
            base_val = baseline_metrics.get(metric) if baseline_metrics else None
            direction = PerformanceValidationEngine.TASK_METRIC_DIRECTIONS.get(metric.lower(), "HIGHER_IS_BETTER")

            if base_val is None:
                results[metric] = {
                    "baseline": None,
                    "post_change": post_val,
                    "delta": None,
                    "status": "UNKNOWN_BASELINE",
                    "direction": direction,
                }
            else:
                delta = round(post_val - base_val, 6)
                if direction == "HIGHER_IS_BETTER":
                    is_improved = delta > 0
                    is_regressed = delta < -tolerable_degradation
                else:
                    is_improved = delta < 0
                    is_regressed = delta > tolerable_degradation

                results[metric] = {
                    "baseline": base_val,
                    "post_change": post_val,
                    "delta": delta,
                    "is_improved": is_improved,
                    "is_regressed": is_regressed,
                    "status": "IMPROVED" if is_improved else ("REGRESSED" if is_regressed else "MAINTAINED"),
                    "direction": direction,
                }

        return results
