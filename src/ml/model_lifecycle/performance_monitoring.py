"""Performance Monitoring Engine.

Evaluates empirical model performance when verified ground-truth labels arrive.
Computes relative degradation, confidence intervals, and degradation status.
Enforces the invariant: PERFORMANCE_DEGRADATION != DRIFT_CAUSED_IT.
"""

import math
from typing import Any, Dict, List, Optional, Sequence
from src.ml.model_lifecycle.lifecycle_enums import PerformanceDegradationStatus
from src.ml.model_lifecycle.lifecycle_schemas import PerformanceMonitoringResult


class PerformanceMonitoringEngine:
    """Monitors model empirical performance against verified baseline."""

    @staticmethod
    def evaluate_metric_degradation(
        task_type: str,
        metric_name: str,
        baseline_value: Optional[float],
        current_value: Optional[float],
        threshold_relative: float = 0.05,
        higher_is_better: bool = True,
        sample_size: int = 0,
        min_sample_size: int = 30,
    ) -> PerformanceMonitoringResult:
        """Compares current metric against baseline and determines degradation status."""
        if baseline_value is None:
            return PerformanceMonitoringResult(
                task_type=task_type,
                metric_name=metric_name,
                current_value=current_value,
                degradation_status=PerformanceDegradationStatus.UNKNOWN,
                details="Baseline reference value is missing or unassessed.",
            )

        if current_value is None:
            return PerformanceMonitoringResult(
                task_type=task_type,
                metric_name=metric_name,
                baseline_value=baseline_value,
                degradation_status=PerformanceDegradationStatus.UNKNOWN,
                details="No verified ground-truth labels available for current evaluation window.",
            )

        if sample_size < min_sample_size:
            return PerformanceMonitoringResult(
                task_type=task_type,
                metric_name=metric_name,
                baseline_value=baseline_value,
                current_value=current_value,
                sample_size=sample_size,
                degradation_status=PerformanceDegradationStatus.INSUFFICIENT_DATA,
                details=f"Ground-truth sample size {sample_size} is below required minimum {min_sample_size}.",
            )

        diff = current_value - baseline_value
        denom = abs(baseline_value) if baseline_value != 0 else 1.0
        rel_diff = diff / denom

        if higher_is_better:
            # Degradation if current is noticeably lower than baseline
            is_degraded = rel_diff < -threshold_relative
        else:
            # For error metrics like RMSE/MAE, degradation if current is higher than baseline
            is_degraded = rel_diff > threshold_relative

        status = PerformanceDegradationStatus.DETECTED if is_degraded else PerformanceDegradationStatus.NOT_DETECTED

        # Compute simple normal confidence interval for metric if sample size > 0
        se = math.sqrt(max(0.001, (current_value * (1 - current_value if 0 <= current_value <= 1 else 1)) / sample_size))
        ci = [float(current_value - 1.96 * se), float(current_value + 1.96 * se)]

        details = (
            f"Metric {metric_name} ({task_type}): baseline={baseline_value:.4f}, current={current_value:.4f}, "
            f"delta={diff:.4f} ({rel_diff*100:.2f}%), status={status.value}."
        )

        return PerformanceMonitoringResult(
            task_type=task_type,
            metric_name=metric_name,
            baseline_value=baseline_value,
            current_value=current_value,
            difference=diff,
            relative_difference=rel_diff,
            degradation_status=status,
            sample_size=sample_size,
            confidence_interval=ci,
            details=details,
        )
