"""
Phase 16: Benchmark Metric Evaluator & Stability Analyzer.
Computes fold-level aggregations, confidence intervals, cross-validation stability,
and evidence quality assessments.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from scipy import stats

from src.ml.benchmarking.benchmark_schema import (
    PRIMARY_METRICS_BY_TASK, METRIC_DIRECTIONS, EvidenceQuality,
    MINIMUM_EVALUATION_SAMPLES
)


class BenchmarkEvaluator:
    """Aggregates cross-validation fold metrics, evaluates stability, and determines evidence quality."""

    @classmethod
    def aggregate_fold_metrics(
        cls,
        fold_results: List[Dict[str, Any]],
        task_type: str
    ) -> Dict[str, Any]:
        """
        Computes mean, std, median, min, max, range, and 95% confidence intervals
        across successful cross-validation folds.
        """
        successful_folds = [f for f in fold_results if f.get("status") == "SUCCESS" and f.get("metrics")]
        k = len(successful_folds)
        if k == 0:
            return {
                "success": False,
                "error": "No folds evaluated successfully.",
                "metrics_summary": {}
            }

        # Gather metric keys present in the first successful fold
        metric_keys = list(successful_folds[0]["metrics"].keys())
        summary: Dict[str, Dict[str, Any]] = {}

        for m_key in metric_keys:
            vals = [float(f["metrics"][m_key]) for f in successful_folds if m_key in f["metrics"]]
            if not vals:
                continue

            arr = np.array(vals)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            median_val = float(np.median(arr))
            min_val = float(np.min(arr))
            max_val = float(np.max(arr))
            val_range = float(max_val - min_val)

            # 95% Confidence Interval across folds using Student-t distribution
            if len(arr) >= 2 and std_val > 1e-6:
                se = std_val / np.sqrt(len(arr))
                # Student-t critical value for df = len(arr) - 1, 95% CI
                t_crit = stats.t.ppf(0.975, df=len(arr) - 1)
                ci_lower = round(float(mean_val - t_crit * se), 4)
                ci_upper = round(float(mean_val + t_crit * se), 4)
                ci = [ci_lower, ci_upper]
            else:
                ci = [round(mean_val, 4), round(mean_val, 4)]

            direction = METRIC_DIRECTIONS.get(m_key, "HIGHER_IS_BETTER")

            summary[m_key] = {
                "mean": round(mean_val, 4),
                "std": round(std_val, 4),
                "median": round(median_val, 4),
                "min": round(min_val, 4),
                "max": round(max_val, 4),
                "range": round(val_range, 4),
                "confidence_interval_95": ci,
                "direction": direction
            }

        primary_metric_name = PRIMARY_METRICS_BY_TASK.get(task_type, "F1")
        primary_summary = summary.get(primary_metric_name, {})
        primary_std = primary_summary.get("std", 0.0)

        # Cross-validation stability evaluation
        if primary_std <= 0.03:
            stability_status = "HIGH_STABILITY"
        elif primary_std <= 0.08:
            stability_status = "MODERATE_STABILITY"
        else:
            stability_status = "LOW_STABILITY"

        return {
            "success": True,
            "successful_folds": k,
            "total_folds": len(fold_results),
            "primary_metric": primary_metric_name,
            "primary_mean": primary_summary.get("mean", 0.0),
            "primary_std": primary_std,
            "primary_ci_95": primary_summary.get("confidence_interval_95", [0.0, 0.0]),
            "cv_stability_status": stability_status,
            "metrics_summary": summary
        }

    @classmethod
    def evaluate_evidence_quality(
        cls,
        total_samples: int,
        successful_folds: int,
        total_folds: int,
        primary_std: float
    ) -> str:
        """
        Objectively determines Evidence Quality based on sample size,
        fold execution completeness, and stability.
        """
        if total_samples < MINIMUM_EVALUATION_SAMPLES:
            return EvidenceQuality.INSUFFICIENT_EVIDENCE.value

        if successful_folds < total_folds or successful_folds < 3:
            return EvidenceQuality.LIMITED_EVIDENCE.value

        if total_samples >= 100 and primary_std <= 0.06:
            return EvidenceQuality.STRONG_EVIDENCE.value

        return EvidenceQuality.MODERATE_EVIDENCE.value

    @classmethod
    def compute_fold_paired_difference(
        cls,
        folds_a: List[Dict[str, Any]],
        folds_b: List[Dict[str, Any]],
        metric_name: str
    ) -> Dict[str, Any]:
        """
        Computes paired fold-by-fold differences between two candidate models across matched folds.
        Delta = Metric_A - Metric_B.
        """
        deltas = []
        for fa, fb in zip(folds_a, folds_b):
            if fa.get("status") == "SUCCESS" and fb.get("status") == "SUCCESS":
                val_a = fa.get("metrics", {}).get(metric_name)
                val_b = fb.get("metrics", {}).get(metric_name)
                if val_a is not None and val_b is not None:
                    deltas.append(float(val_a) - float(val_b))

        if not deltas:
            return {
                "has_comparison": False,
                "reason": "No matched successful folds available."
            }

        arr = np.array(deltas)
        mean_delta = float(np.mean(arr))
        std_delta = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

        if len(arr) >= 2 and std_delta > 1e-6:
            se = std_delta / np.sqrt(len(arr))
            t_crit = stats.t.ppf(0.975, df=len(arr) - 1)
            ci = [round(mean_delta - t_crit * se, 4), round(mean_delta + t_crit * se, 4)]
            is_significant = bool((ci[0] > 0 and ci[1] > 0) or (ci[0] < 0 and ci[1] < 0))
        else:
            ci = [round(mean_delta, 4), round(mean_delta, 4)]
            is_significant = False

        return {
            "has_comparison": True,
            "matched_folds": len(deltas),
            "mean_delta": round(mean_delta, 4),
            "std_delta": round(std_delta, 4),
            "confidence_interval_95": ci,
            "is_statistically_significant": bool(is_significant)
        }
