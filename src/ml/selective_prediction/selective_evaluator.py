"""
Phase 18: Selective Evaluator.
Computes bootstrap confidence intervals for selective metrics,
and generates joint selective performance gain summaries.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from src.ml.benchmarking.benchmark_schema import TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
from src.ml.selective_prediction.risk_coverage import RiskCoverageEngine


class SelectiveEvaluator:
    """Calculates bootstrap uncertainty intervals and joint performance-coverage trade-offs."""

    @classmethod
    def compute_bootstrap_uncertainty(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray,
        task_type: str,
        n_bootstraps: int = 500,
        random_seed: int = 42,
        eval_coverage: float = 0.70
    ) -> Dict[str, Any]:
        """
        Calculates 95% paired bootstrap confidence intervals for AURC and selective risk at target coverage.
        Observations (confidence, prediction, y_true) are paired and jointly resampled.
        """
        n_samples = len(confidences)
        if n_samples < 10:
            return {
                "aurc_ci_95": None,
                "selective_risk_ci_95": None,
                "n_bootstraps": 0,
                "resampling": "paired"
            }

        rng = np.random.RandomState(random_seed)
        aurc_bootstraps: List[float] = []
        risk_at_cov_bootstraps: List[float] = []

        grid = [0.20, 0.40, 0.60, 0.80, 1.00]

        for _ in range(n_bootstraps):
            # Paired resampling with replacement
            idx = rng.choice(n_samples, size=n_samples, replace=True)
            b_conf = confidences[idx]
            b_preds = predictions[idx]
            b_true = y_true[idx]

            # Compute mini curve for bootstrap
            rc_res = RiskCoverageEngine.compute_risk_coverage_curve(
                confidences=b_conf,
                predictions=b_preds,
                y_true=b_true,
                task_type=task_type,
                coverage_grid=grid
            )
            aurc_bootstraps.append(rc_res["aurc"])

            # Risk at target coverage
            k = max(1, int(round(eval_coverage * n_samples)))
            sort_i = np.argsort(-b_conf, kind="mergesort")
            sel_k = sort_i[:k]
            sub_err, _ = RiskCoverageEngine._compute_subset_metrics(
                b_preds[sel_k], b_true[sel_k], task_type
            )
            risk_at_cov_bootstraps.append(sub_err)

        aurc_lower = float(np.percentile(aurc_bootstraps, 2.5))
        aurc_upper = float(np.percentile(aurc_bootstraps, 97.5))

        risk_lower = float(np.percentile(risk_at_cov_bootstraps, 2.5))
        risk_upper = float(np.percentile(risk_at_cov_bootstraps, 97.5))

        return {
            "aurc_ci_95": [round(aurc_lower, 4), round(aurc_upper, 4)],
            "selective_risk_at_cov_ci_95": [round(risk_lower, 4), round(risk_upper, 4)],
            "target_coverage_evaluated": eval_coverage,
            "n_bootstraps": n_bootstraps,
            "resampling_strategy": "paired_matched_observations"
        }

    @classmethod
    def compute_joint_performance_gain(
        cls,
        full_coverage_metrics: Dict[str, Any],
        operating_point: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Formulates joint performance-coverage trade-off reporting.
        Never states performance gain without stating corresponding coverage reduction.
        """
        full_acc = full_coverage_metrics.get("accuracy", 0.0)
        full_f1 = full_coverage_metrics.get("f1", 0.0)
        full_risk = full_coverage_metrics.get("error_rate", 0.0)

        sel_cov = operating_point.get("coverage", 1.0)
        sel_abst = operating_point.get("abstention_rate", 0.0)
        sel_acc = operating_point.get("accuracy") or (1.0 - operating_point.get("selective_risk", 0.0))
        sel_f1 = operating_point.get("f1") or 0.0
        sel_risk = operating_point.get("selective_risk", full_risk)

        acc_gain = round(float(sel_acc - full_acc), 4)
        f1_gain = round(float(sel_f1 - full_f1), 4)
        cov_reduction = round(float(1.0 - sel_cov), 4)

        if full_risk > 0:
            risk_reduction_pct = round(float((full_risk - sel_risk) / full_risk) * 100.0, 2)
        else:
            risk_reduction_pct = 0.0

        interpretation = (
            f"At {sel_cov * 100:.1f}% observed coverage (abstaining on {sel_abst * 100:.1f}%), "
            f"empirical selective risk was {sel_risk * 100:.1f}% (vs {full_risk * 100:.1f}% at full coverage). "
            f"Observed accuracy among accepted predictions was {sel_acc * 100:.1f}%."
        )

        return {
            "full_coverage_accuracy": full_acc,
            "selective_accuracy": round(sel_acc, 4),
            "accuracy_gain": acc_gain,
            "full_coverage_f1": full_f1,
            "selective_f1": round(sel_f1, 4),
            "f1_gain": f1_gain,
            "full_coverage_risk": full_risk,
            "selective_risk": round(sel_risk, 4),
            "observed_risk_reduction_pct": risk_reduction_pct,
            "coverage": sel_cov,
            "abstention_rate": sel_abst,
            "joint_interpretation": interpretation
        }
