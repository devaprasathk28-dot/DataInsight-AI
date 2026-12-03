"""Prediction Monitoring Engine.

Analyzes outgoing prediction distributions, class probabilities, entropy,
confidence scores, and abstention behavior without ground-truth labels.
"""

import math
from typing import Any, Dict, List, Optional, Sequence
from src.ml.model_lifecycle.lifecycle_schemas import PredictionMonitoringResult


class PredictionMonitoringEngine:
    """Monitors live model prediction outputs."""

    @staticmethod
    def calculate_entropy(probabilities: Sequence[float]) -> float:
        """Calculates Shannon entropy across class distributions."""
        entropy = 0.0
        for p in probabilities:
            if p > 0:
                entropy -= p * math.log2(p)
        return float(entropy)

    @classmethod
    def evaluate_classification_predictions(
        cls,
        class_predictions: Sequence[Any],
        confidences: Optional[Sequence[float]] = None,
        abstention_count: int = 0,
    ) -> PredictionMonitoringResult:
        """Summarizes classification prediction distribution and confidence."""
        sample_size = len(class_predictions)
        if sample_size == 0:
            return PredictionMonitoringResult(
                task_type="CLASSIFICATION",
                sample_size=0,
                details="No prediction records available.",
            )

        freqs: Dict[str, float] = {}
        for c in class_predictions:
            key = str(c)
            freqs[key] = freqs.get(key, 0.0) + 1.0

        for k in freqs:
            freqs[k] = freqs[k] / sample_size

        probs = list(freqs.values())
        entropy = cls.calculate_entropy(probs)
        abstention_rate = abstention_count / (sample_size + abstention_count) if (sample_size + abstention_count) > 0 else 0.0

        conf_dist: Dict[str, float] = {}
        if confidences:
            mean_conf = sum(confidences) / len(confidences)
            conf_dist["mean_confidence"] = float(mean_conf)
            conf_dist["min_confidence"] = float(min(confidences))
            conf_dist["max_confidence"] = float(max(confidences))

        return PredictionMonitoringResult(
            task_type="CLASSIFICATION",
            sample_size=sample_size,
            class_frequencies=freqs,
            confidence_distribution=conf_dist,
            prediction_entropy=entropy,
            abstention_rate=abstention_rate,
            details=f"Processed {sample_size} predictions across {len(freqs)} classes.",
        )

    @classmethod
    def evaluate_regression_predictions(
        cls,
        predictions: Sequence[float],
        abstention_count: int = 0,
    ) -> PredictionMonitoringResult:
        """Summarizes continuous regression prediction outputs."""
        sample_size = len(predictions)
        if sample_size == 0:
            return PredictionMonitoringResult(
                task_type="REGRESSION",
                sample_size=0,
                details="No regression predictions recorded.",
            )

        mean_val = sum(predictions) / sample_size
        variance = sum((x - mean_val) ** 2 for x in predictions) / sample_size
        sorted_p = sorted(predictions)

        quantiles = {
            "p10": float(sorted_p[int(0.10 * (sample_size - 1))]),
            "p50": float(sorted_p[int(0.50 * (sample_size - 1))]),
            "p90": float(sorted_p[int(0.90 * (sample_size - 1))]),
            "min": float(sorted_p[0]),
            "max": float(sorted_p[-1]),
        }
        abstention_rate = abstention_count / (sample_size + abstention_count) if (sample_size + abstention_count) > 0 else 0.0

        return PredictionMonitoringResult(
            task_type="REGRESSION",
            sample_size=sample_size,
            mean_prediction=float(mean_val),
            variance=float(variance),
            quantiles=quantiles,
            abstention_rate=abstention_rate,
            details=f"Regression stream: mean={mean_val:.4f}, std={math.sqrt(variance):.4f}, n={sample_size}.",
        )
