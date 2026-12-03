"""
Phase 17: Calibration Evaluator.
Computes Brier score, Log Loss, Expected Calibration Error (ECE),
Maximum Calibration Error (MCE), reliability curves, confidence-vs-error analysis,
threshold analysis, and multiclass / multilabel decompositions.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.ml.calibration.calibration_schema import (
    CalibrationStatus, ECE_THRESHOLD_WELL_CALIBRATED, ECE_THRESHOLD_MODERATE,
    ECE_THRESHOLD_HIGH, MINIMUM_CALIBRATION_SAMPLES, DEFAULT_CALIBRATION_BINS,
    MINIMUM_CALIBRATION_BIN_SAMPLES,
    DEFAULT_THRESHOLD_SWEEP, CONFIDENCE_BUCKETS, HIGH_CONFIDENCE_THRESHOLD,
    HIGH_CONFIDENCE_ERROR_RATE_THRESHOLD, MIN_SAMPLES_FOR_ERROR_ALERT
)


class CalibrationEvaluator:
    """Core mathematical engine for empirical probability calibration evaluation."""

    @staticmethod
    def _status_for_ece(ece: float, n_samples: int, bins: List[Dict[str, Any]]) -> str:
        sparse_bins = any(
            0 < bin_data["sample_count"] < MINIMUM_CALIBRATION_BIN_SAMPLES
            for bin_data in bins
        )
        if n_samples < MINIMUM_CALIBRATION_SAMPLES or sparse_bins:
            return CalibrationStatus.INSUFFICIENT_EVIDENCE.value
        if ece <= ECE_THRESHOLD_WELL_CALIBRATED:
            return CalibrationStatus.WELL_CALIBRATED.value
        if ece <= ECE_THRESHOLD_MODERATE:
            return CalibrationStatus.MODERATE_CALIBRATION_ERROR.value
        if ece <= ECE_THRESHOLD_HIGH:
            return CalibrationStatus.HIGH_CALIBRATION_ERROR.value
        return CalibrationStatus.SEVERE_CALIBRATION_ERROR.value

    @staticmethod
    def compute_binary_metrics(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = DEFAULT_CALIBRATION_BINS
    ) -> Dict[str, Any]:
        """
        Calculates complete binary calibration metrics:
        Brier score, Log loss, ECE, MCE, reliability bins,
        confidence-vs-error breakdown, and threshold sweep.
        """
        y_true = np.asarray(y_true, dtype=int).ravel()
        y_prob = np.asarray(y_prob, dtype=float).ravel()
        n_samples = len(y_true)

        if n_samples == 0:
            raise ValueError("y_true and y_prob must contain at least 1 observation.")
        if len(y_prob) != n_samples:
            raise ValueError("y_true and y_prob must have the same number of observations.")
        if not np.isin(y_true, [0, 1]).all():
            raise ValueError("Binary calibration labels must contain only 0 and 1.")
        if not np.isfinite(y_prob).all() or np.any((y_prob < 0.0) | (y_prob > 1.0)):
            raise ValueError("Predicted probabilities must be finite values in [0, 1].")

        # 1. Brier Score & Log Loss
        brier = float(brier_score_loss(y_true, y_prob))
        eps = 1e-15
        p_clipped = np.clip(y_prob, eps, 1.0 - eps)
        # Binary log loss
        ll = float(-np.mean(y_true * np.log(p_clipped) + (1 - y_true) * np.log(1 - p_clipped)))

        # 2. Probability Binning & ECE / MCE
        bins_data, ece, mce = CalibrationEvaluator.compute_reliability_bins(y_true, y_prob, n_bins)

        # 3. Confidence vs Error Breakdown
        conf_error_analysis = CalibrationEvaluator.analyze_confidence_vs_error(y_true, y_prob)

        # 4. Binary Threshold Analysis
        threshold_curve = CalibrationEvaluator.compute_threshold_curve(y_true, y_prob)

        # 5. Status determination
        status = CalibrationEvaluator._status_for_ece(ece, n_samples, bins_data)

        return {
            "sample_size": n_samples,
            "brier_score": round(brier, 4),
            "log_loss": round(ll, 4),
            "ece": round(ece, 4),
            "mce": round(mce, 4),
            "calibration_status": status,
            "bins": bins_data,
            "confidence_error_analysis": conf_error_analysis,
            "threshold_curve": threshold_curve,
            "reliability_diagram": [
                {
                    "bin_index": b["bin_index"],
                    "mean_confidence": b["mean_confidence"],
                    "observed_frequency": b["observed_frequency"],
                    "sample_count": b["sample_count"]
                }
                for b in bins_data if not b["is_empty"]
            ]
        }

    @staticmethod
    def compute_reliability_bins(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = DEFAULT_CALIBRATION_BINS
    ) -> Tuple[List[Dict[str, Any]], float, float]:
        """
        Divides probabilities into n_bins equal-width intervals [0, 1/K), ..., [(K-1)/K, 1.0].
        Returns (bins_data, ece, mce).
        """
        n_samples = len(y_true)
        if n_bins < 1 or n_bins > 100:
            raise ValueError("n_bins must be between 1 and 100.")
        if len(y_prob) != n_samples:
            raise ValueError("y_true and y_prob must have the same number of observations.")
        if not np.isfinite(y_prob).all() or np.any((y_prob < 0.0) | (y_prob > 1.0)):
            raise ValueError("Predicted probabilities must be finite values in [0, 1].")
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        bins_data: List[Dict[str, Any]] = []

        total_weighted_gap = 0.0
        max_gap = 0.0
        evaluated_samples = 0

        for i in range(n_bins):
            lower = float(bin_boundaries[i])
            upper = float(bin_boundaries[i + 1])

            if i == n_bins - 1:
                mask = (y_prob >= lower) & (y_prob <= upper)
            else:
                mask = (y_prob >= lower) & (y_prob < upper)

            count = int(np.sum(mask))

            if count > 0:
                mean_conf = float(np.mean(y_prob[mask]))
                obs_freq = float(np.mean(y_true[mask]))
                gap = float(abs(mean_conf - obs_freq))

                total_weighted_gap += count * gap
                evaluated_samples += count
                if gap > max_gap:
                    max_gap = gap

                bins_data.append({
                    "bin_index": i + 1,
                    "bin_lower": round(lower, 2),
                    "bin_upper": round(upper, 2),
                    "bin_range": f"[{lower:.1f}, {upper:.1f}{']' if i == n_bins - 1 else ')'}",
                    "sample_count": count,
                    "mean_confidence": round(mean_conf, 4),
                    "observed_frequency": round(obs_freq, 4),
                    "calibration_gap": round(gap, 4),
                    "evidence_status": (
                        "ADEQUATE_BIN_EVIDENCE"
                        if count >= MINIMUM_CALIBRATION_BIN_SAMPLES
                        else "INSUFFICIENT_BIN_EVIDENCE"
                    ),
                    "is_empty": False
                })
            else:
                bins_data.append({
                    "bin_index": i + 1,
                    "bin_lower": round(lower, 2),
                    "bin_upper": round(upper, 2),
                    "bin_range": f"[{lower:.1f}, {upper:.1f}{']' if i == n_bins - 1 else ')'}",
                    "sample_count": 0,
                    "mean_confidence": None,
                    "observed_frequency": None,
                    "calibration_gap": None,
                    "evidence_status": "EMPTY_BIN",
                    "is_empty": True
                })

        ece = (total_weighted_gap / n_samples) if n_samples > 0 else 0.0
        mce = max_gap

        return bins_data, ece, mce

    @staticmethod
    def analyze_confidence_vs_error(
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, Any]:
        """
        Segments predictions into standard confidence intervals:
        0-20%, 20-40%, 40-60%, 60-80%, 80-100%.
        Identifies whether higher confidence maps to lower error,
        and alerts on HIGH_CONFIDENCE_ERROR if >=80% confidence has elevated error rate.
        """
        n_samples = len(y_true)
        bucket_results: List[Dict[str, Any]] = []

        has_high_conf_error = False
        high_conf_error_rate = 0.0
        high_conf_sample_count = 0
        predicted_labels = (y_prob >= 0.5).astype(int)
        prediction_confidence = np.maximum(y_prob, 1.0 - y_prob)

        for b in CONFIDENCE_BUCKETS:
            lower = b["lower"]
            upper = b["upper"]

            if upper == 1.0:
                mask = (prediction_confidence >= lower) & (prediction_confidence <= upper)
            else:
                mask = (prediction_confidence >= lower) & (prediction_confidence < upper)

            count = int(np.sum(mask))

            if count > 0:
                subset_true = y_true[mask]
                subset_confidence = prediction_confidence[mask]
                subset_pred = predicted_labels[mask]

                avg_conf = float(np.mean(subset_confidence))
                errors = int(np.sum(subset_pred != subset_true))
                error_rate = float(errors / count)
                accuracy = float(1.0 - error_rate)
                obs_freq = float(accuracy)
                calib_gap = float(abs(avg_conf - obs_freq))

                if b["name"] == "80-100%":
                    high_conf_sample_count = count
                    high_conf_error_rate = error_rate
                    if count >= MIN_SAMPLES_FOR_ERROR_ALERT and error_rate > HIGH_CONFIDENCE_ERROR_RATE_THRESHOLD:
                        has_high_conf_error = True

                bucket_results.append({
                    "bucket": b["name"],
                    "lower": lower,
                    "upper": upper,
                    "sample_count": count,
                    "average_confidence": round(avg_conf, 4),
                    "error_count": errors,
                    "error_rate": round(error_rate, 4),
                    "accuracy": round(accuracy, 4),
                    "calibration_gap": round(calib_gap, 4),
                    "is_empty": False
                })
            else:
                bucket_results.append({
                    "bucket": b["name"],
                    "lower": lower,
                    "upper": upper,
                    "sample_count": 0,
                    "average_confidence": None,
                    "error_count": 0,
                    "error_rate": None,
                    "accuracy": None,
                    "calibration_gap": None,
                    "is_empty": True
                })

        return {
            "buckets": bucket_results,
            "has_high_confidence_error": has_high_conf_error,
            "high_confidence_error_rate": round(high_conf_error_rate, 4) if high_conf_sample_count > 0 else 0.0,
            "high_confidence_sample_count": high_conf_sample_count,
            "high_confidence_alert": (
                f"High-confidence predictions (>=80%) exhibited an observed error rate of {high_conf_error_rate * 100:.1f}% "
                f"across {high_conf_sample_count} observations. Caution advised when treating confidence as certainty."
                if has_high_conf_error else "High-confidence predictions aligned with observed low error rates."
            )
        }

    @staticmethod
    def compute_threshold_curve(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        thresholds: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Evaluates binary classification performance across decision thresholds (0.10 to 0.90).
        Identifies the observed F1-maximizing threshold on the benchmark evaluation.
        """
        thresholds = thresholds or DEFAULT_THRESHOLD_SWEEP
        results: List[Dict[str, Any]] = []

        best_f1 = -1.0
        best_threshold = 0.50

        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)

            tp = int(np.sum((y_pred == 1) & (y_true == 1)))
            fp = int(np.sum((y_pred == 1) & (y_true == 0)))
            tn = int(np.sum((y_pred == 0) & (y_true == 0)))
            fn = int(np.sum((y_pred == 0) & (y_true == 1)))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t

            results.append({
                "threshold": round(float(t), 2),
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1": round(float(f1), 4),
                "specificity": round(float(specificity), 4),
                "accuracy": round(float(accuracy), 4)
            })

        return {
            "threshold_sweep": results,
            "best_f1_threshold": round(float(best_threshold), 2),
            "best_observed_f1": round(float(best_f1), 4),
            "caveat": "Best threshold maximizes observed F1 on the benchmark evaluation; external costs and validation evidence should determine production decision policies."
        }

    @staticmethod
    def compute_multiclass_metrics(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        class_names: Optional[List[str]] = None,
        n_bins: int = DEFAULT_CALIBRATION_BINS
    ) -> Dict[str, Any]:
        """
        Computes multiclass calibration decomposition:
        Multiclass Brier score, Multiclass Log Loss, class-wise one-vs-rest calibration,
        and Macro ECE across classes.
        """
        y_true = np.asarray(y_true)
        y_prob = np.asarray(y_prob, dtype=float)
        if y_prob.ndim != 2 or y_true.ndim != 1 or len(y_true) != len(y_prob):
            raise ValueError("Multiclass labels and probability matrix have incompatible dimensions.")
        if not len(y_true) or y_prob.shape[1] < 2:
            raise ValueError("Multiclass calibration requires observations and at least two classes.")
        if not np.isfinite(y_prob).all() or np.any((y_prob < 0.0) | (y_prob > 1.0)):
            raise ValueError("Predicted probabilities must be finite values in [0, 1].")
        n_samples, n_classes = y_prob.shape

        if class_names is None:
            class_names = [f"class_{c}" for c in range(n_classes)]

        # One-hot encode ground truth
        y_one_hot = np.zeros((n_samples, n_classes), dtype=int)
        for i, val in enumerate(y_true):
            try:
                c_idx = int(val)
                if 0 <= c_idx < n_classes:
                    y_one_hot[i, c_idx] = 1
            except Exception:
                pass

        # Multiclass Brier Score: 1/N * sum_i sum_c (p_ic - y_ic)^2
        mc_brier = float(np.mean(np.sum((y_prob - y_one_hot) ** 2, axis=1)))

        # Multiclass Log Loss
        eps = 1e-15
        p_clip = np.clip(y_prob, eps, 1.0 - eps)
        # Normalize rows to sum to 1
        p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
        mc_logloss = float(-np.mean(np.sum(y_one_hot * np.log(p_clip), axis=1)))

        # Class-wise calibration
        class_metrics: Dict[str, Any] = {}
        class_eces: List[float] = []
        class_briers: List[float] = []

        for c_idx in range(n_classes):
            c_name = class_names[c_idx]
            y_c_true = y_one_hot[:, c_idx]
            y_c_prob = y_prob[:, c_idx]

            c_brier = float(brier_score_loss(y_c_true, y_c_prob))
            bins_c, c_ece, c_mce = CalibrationEvaluator.compute_reliability_bins(y_c_true, y_c_prob, n_bins)

            class_eces.append(c_ece)
            class_briers.append(c_brier)

            class_metrics[c_name] = {
                "class_index": c_idx,
                "class_name": c_name,
                "sample_positive_count": int(np.sum(y_c_true)),
                "brier_score": round(c_brier, 4),
                "ece": round(c_ece, 4),
                "mce": round(c_mce, 4),
                "bins": bins_c
            }

        macro_ece = float(np.mean(class_eces)) if class_eces else 0.0
        macro_brier = float(np.mean(class_briers)) if class_briers else 0.0

        all_class_bins = [
            bin_data
            for class_data in class_metrics.values()
            for bin_data in class_data["bins"]
        ]
        status = CalibrationEvaluator._status_for_ece(macro_ece, n_samples, all_class_bins)

        return {
            "sample_size": n_samples,
            "num_classes": n_classes,
            "brier_score": round(mc_brier, 4),
            "log_loss": round(mc_logloss, 4),
            "ece": round(macro_ece, 4),
            "macro_brier": round(macro_brier, 4),
            "macro_ece": round(macro_ece, 4),
            "calibration_status": status,
            "class_metrics": class_metrics
        }

    @staticmethod
    def compute_multilabel_metrics(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        label_names: Optional[List[str]] = None,
        n_bins: int = DEFAULT_CALIBRATION_BINS
    ) -> Dict[str, Any]:
        """
        Computes independent per-label calibration metrics for multilabel tasks:
        Per-label Brier, ECE, MCE, reliability bins, and Macro Brier / ECE.
        """
        y_true = np.asarray(y_true, dtype=int)
        y_prob = np.asarray(y_prob, dtype=float)
        if y_true.ndim != 2 or y_prob.ndim != 2 or y_true.shape != y_prob.shape:
            raise ValueError("Multilabel labels and probability matrix must have the same 2D shape.")
        if not len(y_true) or not y_true.shape[1]:
            raise ValueError("Multilabel calibration requires observations and at least one label.")
        if not np.isin(y_true, [0, 1]).all():
            raise ValueError("Multilabel calibration labels must contain only 0 and 1.")
        if not np.isfinite(y_prob).all() or np.any((y_prob < 0.0) | (y_prob > 1.0)):
            raise ValueError("Predicted probabilities must be finite values in [0, 1].")
        n_samples, n_labels = y_prob.shape

        if label_names is None:
            label_names = [f"label_{l}" for l in range(n_labels)]

        label_metrics: Dict[str, Any] = {}
        label_eces: List[float] = []
        label_briers: List[float] = []

        for l_idx in range(n_labels):
            l_name = label_names[l_idx]
            y_l_true = y_true[:, l_idx]
            y_l_prob = y_prob[:, l_idx]

            l_brier = float(brier_score_loss(y_l_true, y_l_prob))
            bins_l, l_ece, l_mce = CalibrationEvaluator.compute_reliability_bins(y_l_true, y_l_prob, n_bins)

            label_eces.append(l_ece)
            label_briers.append(l_brier)

            label_metrics[l_name] = {
                "label_index": l_idx,
                "label_name": l_name,
                "positive_count": int(np.sum(y_l_true)),
                "brier_score": round(l_brier, 4),
                "ece": round(l_ece, 4),
                "mce": round(l_mce, 4),
                "bins": bins_l
            }

        macro_ece = float(np.mean(label_eces)) if label_eces else 0.0
        macro_brier = float(np.mean(label_briers)) if label_briers else 0.0

        all_label_bins = [
            bin_data
            for label_data in label_metrics.values()
            for bin_data in label_data["bins"]
        ]
        status = CalibrationEvaluator._status_for_ece(macro_ece, n_samples, all_label_bins)

        return {
            "sample_size": n_samples,
            "num_labels": n_labels,
            "brier_score": round(macro_brier, 4),
            "ece": round(macro_ece, 4),
            "macro_brier": round(macro_brier, 4),
            "macro_ece": round(macro_ece, 4),
            "calibration_status": status,
            "label_metrics": label_metrics
        }
