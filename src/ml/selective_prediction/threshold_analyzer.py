"""
Phase 18: Abstention Threshold Analyzer.
Evaluates confidence rejection thresholds (0.50 to 0.95), identifies empirical
observed benchmark operating points, and checks risk-target feasibility matrices.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from src.ml.benchmarking.benchmark_schema import (
    TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.selective_prediction.selective_schema import (
    DEFAULT_CONFIDENCE_THRESHOLDS,
    MINIMUM_ACCEPTED_SAMPLE_SUPPORT,
    MINIMUM_ACCEPTED_SAMPLE_CRITICAL,
    DEFAULT_RISK_TARGETS,
    DEFAULT_MIN_COVERAGE_TARGETS
)
from src.ml.selective_prediction.risk_coverage import RiskCoverageEngine


class ThresholdAnalyzer:
    """Evaluates confidence-based abstention thresholds and identifies observed operating points."""

    @classmethod
    def evaluate_threshold_sweep(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray,
        task_type: str,
        thresholds: Optional[List[float]] = None
    ) -> List[Dict[str, Any]]:
        """
        Evaluates performance and abstention across confidence thresholds (default 0.50 to 0.95).
        """
        thresh_list = sorted(thresholds or DEFAULT_CONFIDENCE_THRESHOLDS)
        n_total = len(confidences)
        y_t = np.asarray(y_true)

        results: List[Dict[str, Any]] = []

        for tau in thresh_list:
            mask = confidences >= tau
            k = int(np.sum(mask))

            coverage = round(float(k / n_total), 4) if n_total > 0 else 0.0
            abstention_rate = round(float(1.0 - coverage), 4)
            rejected_count = n_total - k

            # Determine sample support status
            if k == 0:
                support_status = "ALL_ABSTAINED"
            elif k < MINIMUM_ACCEPTED_SAMPLE_CRITICAL:
                support_status = "INSUFFICIENT_ACCEPTED_SAMPLE"
            elif k < MINIMUM_ACCEPTED_SAMPLE_SUPPORT:
                support_status = "LOW_SUPPORT"
            else:
                support_status = "READY"

            if k == 0:
                results.append({
                    "confidence_threshold": tau,
                    "coverage": 0.0,
                    "abstention_rate": 1.0,
                    "accepted_count": 0,
                    "rejected_count": n_total,
                    "support_status": support_status,
                    "selective_risk": None,
                    "accuracy": None,
                    "precision": None,
                    "recall": None,
                    "f1": None
                })
                continue

            sub_preds = predictions[mask]
            sub_true = y_t[mask]

            sel_risk, sub_metrics = RiskCoverageEngine._compute_subset_metrics(
                sub_preds, sub_true, task_type
            )

            results.append({
                "confidence_threshold": tau,
                "coverage": coverage,
                "abstention_rate": abstention_rate,
                "accepted_count": k,
                "rejected_count": rejected_count,
                "support_status": support_status,
                "selective_risk": round(sel_risk, 4),
                **sub_metrics
            })

        return results

    @classmethod
    def identify_observed_operating_points(
        cls,
        threshold_results: List[Dict[str, Any]],
        max_acceptable_risk: float = 0.10,
        min_acceptable_coverage: float = 0.70
    ) -> Dict[str, Any]:
        """
        Identifies descriptive observed operating points from empirical benchmark results.
        MUST be labeled OBSERVED_BENCHMARK_OPERATING_POINT, never an automated production policy.
        """
        valid_points = [
            p for p in threshold_results
            if p.get("accepted_count", 0) >= MINIMUM_ACCEPTED_SAMPLE_CRITICAL
            and p.get("selective_risk") is not None
        ]

        if not valid_points:
            return {
                "highest_coverage_under_risk_target": None,
                "lowest_risk_above_coverage_target": None,
                "best_f1_operating_point": None
            }

        # 1. Highest coverage with risk <= max_acceptable_risk
        under_risk = [p for p in valid_points if p["selective_risk"] <= max_acceptable_risk]
        if under_risk:
            highest_cov_pt = max(under_risk, key=lambda p: (p["coverage"], -p["selective_risk"]))
            highest_cov_res = {
                "point_type": "HIGHEST_COVERAGE_UNDER_RISK_TARGET",
                "label": "OBSERVED_BENCHMARK_OPERATING_POINT",
                "confidence_threshold": highest_cov_pt["confidence_threshold"],
                "coverage": highest_cov_pt["coverage"],
                "abstention_rate": highest_cov_pt["abstention_rate"],
                "selective_risk": highest_cov_pt["selective_risk"],
                "accepted_count": highest_cov_pt["accepted_count"],
                "support_status": highest_cov_pt["support_status"],
                "target_risk_limit": max_acceptable_risk
            }
        else:
            highest_cov_res = None

        # 2. Lowest risk with coverage >= min_acceptable_coverage
        above_cov = [p for p in valid_points if p["coverage"] >= min_acceptable_coverage]
        if above_cov:
            lowest_risk_pt = min(above_cov, key=lambda p: (p["selective_risk"], -p["coverage"]))
            lowest_risk_res = {
                "point_type": "LOWEST_RISK_ABOVE_COVERAGE_TARGET",
                "label": "OBSERVED_BENCHMARK_OPERATING_POINT",
                "confidence_threshold": lowest_risk_pt["confidence_threshold"],
                "coverage": lowest_risk_pt["coverage"],
                "abstention_rate": lowest_risk_pt["abstention_rate"],
                "selective_risk": lowest_risk_pt["selective_risk"],
                "accepted_count": lowest_risk_pt["accepted_count"],
                "support_status": lowest_risk_pt["support_status"],
                "min_coverage_limit": min_acceptable_coverage
            }
        else:
            lowest_risk_res = None

        # 3. Best F1 operating point
        best_f1_pt = max(valid_points, key=lambda p: (p.get("f1") or 0.0, p["coverage"]))
        best_f1_res = {
            "point_type": "BEST_F1_OPERATING_POINT",
            "label": "OBSERVED_BENCHMARK_OPERATING_POINT",
            "confidence_threshold": best_f1_pt["confidence_threshold"],
            "coverage": best_f1_pt["coverage"],
            "abstention_rate": best_f1_pt["abstention_rate"],
            "selective_risk": best_f1_pt["selective_risk"],
            "f1": best_f1_pt.get("f1"),
            "accepted_count": best_f1_pt["accepted_count"],
            "support_status": best_f1_pt["support_status"]
        }

        return {
            "highest_coverage_under_risk_target": highest_cov_res,
            "lowest_risk_above_coverage_target": lowest_risk_res,
            "best_f1_operating_point": best_f1_res
        }

    @classmethod
    def evaluate_risk_target_matrix(
        cls,
        threshold_results: List[Dict[str, Any]],
        risk_targets: Optional[List[float]] = None,
        coverage_targets: Optional[List[float]] = None
    ) -> List[Dict[str, Any]]:
        """
        Evaluates whether an empirical operating point exists for combinations of
        risk targets and minimum coverage levels.
        """
        r_targets = risk_targets or DEFAULT_RISK_TARGETS
        c_targets = coverage_targets or DEFAULT_MIN_COVERAGE_TARGETS

        matrix_results: List[Dict[str, Any]] = []

        valid_points = [
            p for p in threshold_results
            if p.get("accepted_count", 0) >= MINIMUM_ACCEPTED_SAMPLE_CRITICAL
            and p.get("selective_risk") is not None
        ]

        for r_limit in r_targets:
            for c_limit in c_targets:
                matching = [
                    p for p in valid_points
                    if p["selective_risk"] <= r_limit and p["coverage"] >= c_limit
                ]
                if matching:
                    best = min(matching, key=lambda p: p["selective_risk"])
                    matrix_results.append({
                        "risk_target": r_limit,
                        "min_coverage": c_limit,
                        "status": "FOUND",
                        "operating_threshold": best["confidence_threshold"],
                        "observed_coverage": best["coverage"],
                        "observed_selective_risk": best["selective_risk"],
                        "accepted_count": best["accepted_count"],
                        "support_status": best["support_status"]
                    })
                else:
                    matrix_results.append({
                        "risk_target": r_limit,
                        "min_coverage": c_limit,
                        "status": "NO_OBSERVED_OPERATING_POINT",
                        "operating_threshold": None,
                        "observed_coverage": None,
                        "observed_selective_risk": None,
                        "accepted_count": 0,
                        "support_status": "NONE"
                    })

        return matrix_results
