"""
Phase 18: Risk-Coverage Engine.
Computes empirical Risk-Coverage curves, Area Under the Risk-Coverage Curve (AURC),
key coverage checkpoints, and observed selective risk reduction metrics.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score
)

from src.ml.benchmarking.benchmark_schema import (
    TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.selective_prediction.selective_schema import (
    DEFAULT_COVERAGE_GRID, KEY_COVERAGE_CHECKPOINTS
)


class RiskCoverageEngine:
    """Computes Risk-Coverage curves, AURC, and selective performance across coverage levels."""

    @classmethod
    def compute_risk_coverage_curve(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray,
        task_type: str,
        coverage_grid: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Generates empirical Risk-Coverage curve points across target coverage levels.

        For each target coverage:
        1. Observations are ranked by confidence descending.
        2. Top k = max(1, round(coverage * N)) observations are accepted.
        3. Selective risk = error rate among accepted observations.
        4. Task-appropriate performance metrics are calculated.
        """
        grid = sorted(coverage_grid or DEFAULT_COVERAGE_GRID)
        n_total = len(confidences)
        if n_total == 0:
            return {
                "curve": [],
                "aurc": 0.0,
                "normalized_aurc": 0.0,
                "full_coverage_risk": 0.0,
                "key_checkpoints": {}
            }

        # Sort indices by confidence descending (stable sort)
        sorted_indices = np.argsort(-confidences, kind="mergesort")
        y_t = np.asarray(y_true)

        # Full coverage baseline
        full_risk, full_metrics = cls._compute_subset_metrics(
            predictions, y_t, task_type
        )

        curve_points: List[Dict[str, Any]] = []

        for target_c in grid:
            k = max(1, int(round(target_c * n_total)))
            k = min(k, n_total)
            accepted_idx = sorted_indices[:k]

            actual_coverage = round(float(k / n_total), 4)
            abstention_rate = round(float(1.0 - actual_coverage), 4)
            accepted_count = k
            rejected_count = n_total - k

            sub_preds = predictions[accepted_idx]
            sub_true = y_t[accepted_idx]
            sub_conf = confidences[accepted_idx]
            min_conf = float(np.min(sub_conf)) if len(sub_conf) > 0 else 0.0

            sel_risk, sub_metrics = cls._compute_subset_metrics(
                sub_preds, sub_true, task_type
            )

            # Observed selective risk reduction vs full coverage
            if full_risk > 0:
                risk_red = round(float((full_risk - sel_risk) / full_risk), 4)
            else:
                risk_red = 0.0

            point = {
                "target_coverage": target_c,
                "coverage": actual_coverage,
                "abstention_rate": abstention_rate,
                "accepted_count": accepted_count,
                "rejected_count": rejected_count,
                "min_confidence_retained": round(min_conf, 4),
                "selective_risk": round(sel_risk, 4),
                "observed_risk_reduction": risk_red,
                **sub_metrics
            }
            curve_points.append(point)

        # Compute AURC via trapezoidal numerical integration
        aurc, norm_aurc = cls.compute_aurc(curve_points, full_risk)

        # Compute key coverage checkpoints (1.0, 0.9, 0.8, 0.7, 0.5, 0.3)
        checkpoints = cls._extract_key_checkpoints(curve_points, full_risk)

        return {
            "curve": curve_points,
            "aurc": round(aurc, 4),
            "normalized_aurc": round(norm_aurc, 4),
            "full_coverage_risk": round(full_risk, 4),
            "full_coverage_metrics": full_metrics,
            "key_checkpoints": checkpoints
        }

    @classmethod
    def compute_aurc(
        cls,
        curve_points: List[Dict[str, Any]],
        full_coverage_risk: float
    ) -> Tuple[float, float]:
        """
        Numerically integrates the empirical Risk-Coverage curve using the trapezoidal rule.
        Lower AURC indicates lower selective risk across coverage levels.
        """
        if not curve_points:
            return 0.0, 0.0

        coverages = [p["coverage"] for p in curve_points]
        risks = [p["selective_risk"] for p in curve_points]

        # Ensure sorted by coverage ascending
        sorted_pairs = sorted(zip(coverages, risks), key=lambda x: x[0])
        cov_sorted = [x[0] for x in sorted_pairs]
        risk_sorted = [x[1] for x in sorted_pairs]

        # If lowest coverage > 0, assume constant risk extrapolation to 0 for lower bound
        if cov_sorted[0] > 0.0:
            cov_sorted = [0.0] + cov_sorted
            risk_sorted = [risk_sorted[0]] + risk_sorted

        # Trapezoidal numerical integration: sum_i (x_{i+1} - x_i) * (y_{i+1} + y_i) / 2
        aurc = float(np.trapezoid(risk_sorted, cov_sorted))
        aurc = max(0.0, aurc)

        if full_coverage_risk > 0:
            norm_aurc = float(aurc / full_coverage_risk)
        else:
            norm_aurc = 0.0

        return aurc, norm_aurc

    @classmethod
    def _compute_subset_metrics(
        cls,
        preds: np.ndarray,
        y_true: np.ndarray,
        task_type: str
    ) -> Tuple[float, Dict[str, Any]]:
        """Calculates selective risk and task-appropriate performance on accepted subset."""
        if len(preds) == 0:
            return 0.0, {"accuracy": 0.0, "error_rate": 0.0}

        if task_type == TASK_BINARY:
            acc = float(accuracy_score(y_true, preds))
            err = 1.0 - acc
            prec = float(precision_score(y_true, preds, zero_division=0))
            rec = float(recall_score(y_true, preds, zero_division=0))
            f1 = float(f1_score(y_true, preds, zero_division=0))
            return err, {
                "accuracy": round(acc, 4),
                "error_rate": round(err, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4)
            }

        elif task_type == TASK_MULTICLASS:
            acc = float(accuracy_score(y_true, preds))
            err = 1.0 - acc
            macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
            macro_prec = float(precision_score(y_true, preds, average="macro", zero_division=0))
            macro_rec = float(recall_score(y_true, preds, average="macro", zero_division=0))
            return err, {
                "accuracy": round(acc, 4),
                "error_rate": round(err, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "precision": round(macro_prec, 4),
                "recall": round(macro_rec, 4),
                "f1": round(macro_f1, 4)
            }

        elif task_type == TASK_MULTILABEL:
            h_loss = float(hamming_loss(y_true, preds))
            # Selective risk in multilabel is the hamming loss (mean label error rate)
            err = h_loss
            micro_f1 = float(f1_score(y_true, preds, average="micro", zero_division=0))
            macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
            jaccard = float(jaccard_score(y_true, preds, average="samples", zero_division=0))
            subset_acc = float(np.mean(np.all(preds == y_true, axis=1)))
            return err, {
                "hamming_loss": round(h_loss, 4),
                "error_rate": round(err, 4),
                "accuracy": round(subset_acc, 4),
                "subset_accuracy": round(subset_acc, 4),
                "micro_f1": round(micro_f1, 4),
                "macro_f1": round(macro_f1, 4),
                "jaccard": round(jaccard, 4),
                "f1": round(micro_f1, 4)
            }

        return 0.0, {}

    @classmethod
    def _extract_key_checkpoints(
        cls,
        curve_points: List[Dict[str, Any]],
        full_risk: float
    ) -> Dict[str, Any]:
        """Extracts risk and observed risk reduction at 100%, 90%, 80%, 70%, 50%, 30% coverage."""
        checkpoints: Dict[str, Any] = {}
        for target_c in KEY_COVERAGE_CHECKPOINTS:
            key_str = f"risk_at_{int(target_c * 100)}pct_coverage"
            # Find closest evaluated point
            closest = min(curve_points, key=lambda p: abs(p["target_coverage"] - target_c))
            checkpoints[key_str] = {
                "target_coverage": target_c,
                "actual_coverage": closest["coverage"],
                "selective_risk": closest["selective_risk"],
                "observed_risk_reduction": closest["observed_risk_reduction"],
                "accepted_count": closest["accepted_count"],
                "accuracy": closest.get("accuracy")
            }
        return checkpoints
