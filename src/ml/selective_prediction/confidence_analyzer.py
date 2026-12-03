"""
Phase 18: Confidence Analyzer.
Extracts prediction confidences, computes confidence distributions,
evaluates confidence buckets (0.0-1.0), and flags high-confidence errors.
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from sklearn.metrics import accuracy_score

from src.ml.benchmarking.benchmark_schema import (
    TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.selective_prediction.selective_schema import (
    PredictionRiskCategory, MultilabelAggregationRule,
    DEFAULT_CONFIDENCE_BUCKETS, HIGH_CONFIDENCE_THRESHOLDS
)


class ConfidenceAnalyzer:
    """Computes confidence scores, risk categories, and error distribution across confidence levels."""

    @classmethod
    def extract_confidence_and_predictions(
        cls,
        y_prob: np.ndarray,
        task_type: str,
        multilabel_rule: str = MultilabelAggregationRule.MIN_LABEL_CONFIDENCE.value,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Extracts sample-level confidence scores and predictions.

        For Binary:
            y_prob can be 1D (positive class probabilities) or 2D (shape N x 2).
            prediction_i = 1 if p_i >= threshold else 0
            confidence_i = max(p_i, 1 - p_i)

        For Multiclass:
            y_prob is 2D (shape N x C).
            prediction_i = argmax_j p_{ij}
            confidence_i = max_j p_{ij}

        For Multilabel:
            y_prob is 2D (shape N x L).
            Each label prediction: 1 if p_{il} >= threshold else 0
            Each label confidence: max(p_{il}, 1 - p_{il})
            Sample confidence aggregated via min (conservative) or mean.
        """
        probs = np.asarray(y_prob, dtype=float)
        n_samples = len(probs)
        if n_samples == 0:
            return {
                "confidences": np.array([]),
                "predictions": np.array([]),
                "risk_categories": []
            }

        if task_type == TASK_BINARY:
            if probs.ndim == 2:
                if probs.shape[1] >= 2:
                    p_pos = probs[:, 1]
                else:
                    p_pos = probs[:, 0]
            else:
                p_pos = probs.ravel()
            
            # Clip probabilities to [0, 1] safely
            p_pos = np.clip(p_pos, 0.0, 1.0)
            predictions = (p_pos >= threshold).astype(int)
            confidences = np.maximum(p_pos, 1.0 - p_pos)
            label_confidences = None

        elif task_type == TASK_MULTICLASS:
            if probs.ndim != 2:
                raise ValueError(f"Multiclass probabilities must be 2D array, got shape {probs.shape}")
            probs = np.clip(probs, 0.0, 1.0)
            predictions = np.argmax(probs, axis=1)
            confidences = np.max(probs, axis=1)
            label_confidences = None

        elif task_type == TASK_MULTILABEL:
            if probs.ndim != 2:
                raise ValueError(f"Multilabel probabilities must be 2D array, got shape {probs.shape}")
            probs = np.clip(probs, 0.0, 1.0)
            predictions = (probs >= threshold).astype(int)
            # Label-wise confidence for the chosen prediction
            label_confidences = np.maximum(probs, 1.0 - probs)
            if multilabel_rule == MultilabelAggregationRule.MEAN_LABEL_CONFIDENCE.value:
                confidences = np.mean(label_confidences, axis=1)
            else:
                confidences = np.min(label_confidences, axis=1)
        else:
            raise ValueError(f"Unsupported task_type for confidence extraction: {task_type}")

        # Assign risk category per sample
        risk_categories = [cls.assign_risk_category(c) for c in confidences]

        return {
            "confidences": confidences,
            "predictions": predictions,
            "label_confidences": label_confidences,
            "risk_categories": risk_categories
        }

    @staticmethod
    def assign_risk_category(confidence: float) -> str:
        """Maps confidence value to configured descriptive category."""
        if confidence >= 0.90:
            return PredictionRiskCategory.VERY_HIGH_CONFIDENCE.value
        elif confidence >= 0.80:
            return PredictionRiskCategory.HIGH_CONFIDENCE.value
        elif confidence >= 0.60:
            return PredictionRiskCategory.MODERATE_CONFIDENCE.value
        else:
            return PredictionRiskCategory.LOW_CONFIDENCE.value

    @classmethod
    def compute_confidence_buckets(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray,
        task_type: str,
        bucket_defs: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Calculates accuracy, error rate, and sample counts across confidence buckets (default 0.0 to 1.0).
        """
        buckets = bucket_defs or DEFAULT_CONFIDENCE_BUCKETS
        n_total = len(confidences)
        bucket_results: List[Dict[str, Any]] = []

        is_multilabel = (task_type == TASK_MULTILABEL)
        y_t = np.asarray(y_true)

        for b in buckets:
            lower = b["lower"]
            upper = b["upper"]
            name = b["name"]

            if upper == 1.0:
                mask = (confidences >= lower) & (confidences <= upper)
            else:
                mask = (confidences >= lower) & (confidences < upper)

            count = int(np.sum(mask))
            if count == 0:
                bucket_results.append({
                    "name": name,
                    "lower": lower,
                    "upper": upper,
                    "sample_count": 0,
                    "percentage_of_samples": 0.0,
                    "mean_confidence": None,
                    "accuracy": None,
                    "error_rate": None,
                    "confidence_minus_accuracy": None
                })
                continue

            b_conf = float(np.mean(confidences[mask]))
            pct = round(float(count / n_total) * 100.0, 2)

            if is_multilabel:
                # Hamming accuracy among bucket samples
                b_preds = predictions[mask]
                b_true = y_t[mask]
                acc = float(np.mean(b_preds == b_true))
            else:
                b_preds = predictions[mask]
                b_true = y_t[mask]
                acc = float(np.mean(b_preds == b_true))

            err = round(1.0 - acc, 4)
            gap = round(b_conf - acc, 4)

            bucket_results.append({
                "name": name,
                "lower": lower,
                "upper": upper,
                "sample_count": count,
                "percentage_of_samples": pct,
                "mean_confidence": round(b_conf, 4),
                "accuracy": round(acc, 4),
                "error_rate": err,
                "confidence_minus_accuracy": gap
            })

        return bucket_results

    @classmethod
    def evaluate_high_confidence_errors(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: np.ndarray,
        task_type: str,
        thresholds: Optional[List[float]] = None
    ) -> List[Dict[str, Any]]:
        """
        Evaluates error rates for predictions exceeding high-confidence thresholds (e.g., 0.80, 0.90, 0.95).
        """
        thresh_list = thresholds or HIGH_CONFIDENCE_THRESHOLDS
        n_total = len(confidences)
        is_multilabel = (task_type == TASK_MULTILABEL)
        y_t = np.asarray(y_true)

        results: List[Dict[str, Any]] = []

        for tau in thresh_list:
            mask = confidences >= tau
            count = int(np.sum(mask))
            coverage = round(float(count / n_total), 4) if n_total > 0 else 0.0

            if count == 0:
                results.append({
                    "confidence_threshold": tau,
                    "sample_count": 0,
                    "coverage": 0.0,
                    "errors": 0,
                    "error_rate": 0.0,
                    "accuracy": 1.0,
                    "has_high_confidence_error": False
                })
                continue

            if is_multilabel:
                # Row is incorrect if any label prediction doesn't match
                row_correct = np.all(predictions[mask] == y_t[mask], axis=1)
                errors = int(np.sum(~row_correct))
                acc = float(np.mean(row_correct))
            else:
                row_correct = (predictions[mask] == y_t[mask])
                errors = int(np.sum(~row_correct))
                acc = float(np.mean(row_correct))

            error_rate = round(float(errors / count), 4)
            # Flag if high confidence has non-trivial error rate
            has_error = (errors > 0 and error_rate >= 0.05)

            results.append({
                "confidence_threshold": tau,
                "sample_count": count,
                "coverage": coverage,
                "errors": errors,
                "error_rate": error_rate,
                "accuracy": round(acc, 4),
                "has_high_confidence_error": has_error
            })

        return results
