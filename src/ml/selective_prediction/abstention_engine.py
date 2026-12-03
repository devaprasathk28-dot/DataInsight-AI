"""
Phase 18: Abstention Engine & Human Review Queue.
Creates a non-destructive review queue flagging risky, abstained, or high-confidence
erroneous observations for human review without altering the underlying model.
"""

from typing import Dict, List, Any, Optional
import numpy as np

from src.ml.benchmarking.benchmark_schema import (
    TASK_BINARY, TASK_MULTICLASS, TASK_MULTILABEL
)
from src.ml.selective_prediction.selective_schema import ReviewFlagReason


class AbstentionEngine:
    """Manages prediction abstention rules and constructs human review queues."""

    @classmethod
    def build_review_queue(
        cls,
        confidences: np.ndarray,
        predictions: np.ndarray,
        y_true: Optional[np.ndarray],
        task_type: str,
        abstention_threshold: float = 0.70,
        high_risk_classes: Optional[List[int]] = None,
        max_queue_items: int = 50,
        observation_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Builds a privacy-safe review queue of prioritized observations.
        Does NOT persist raw features or ground truth arrays.
        """
        n_samples = len(confidences)
        if n_samples == 0:
            return []

        y_t = np.asarray(y_true) if y_true is not None else None
        high_risk_set = set(high_risk_classes or [])

        review_items: List[Dict[str, Any]] = []

        for i in range(n_samples):
            obs_id = observation_ids[i] if observation_ids and i < len(observation_ids) else f"OBS-{i+1:04d}"
            c = float(confidences[i])
            pred = predictions[i]
            
            # Format prediction representation
            if task_type == TASK_MULTILABEL and isinstance(pred, np.ndarray):
                pred_repr = pred.tolist()
            elif isinstance(pred, (np.integer, int)):
                pred_repr = int(pred)
            else:
                pred_repr = str(pred)

            gt_available = (y_t is not None)
            correctness = None

            if gt_available:
                if task_type == TASK_MULTILABEL:
                    correctness = bool(np.array_equal(pred, y_t[i]))
                else:
                    correctness = bool(pred == y_t[i])

            # Determine review flags
            flag_reason = None
            explanation = None
            priority = 0

            # 1. High confidence error (highest priority flag)
            if gt_available and not correctness and c >= 0.80:
                flag_reason = ReviewFlagReason.HIGH_CONFIDENCE_ERROR.value
                explanation = f"Observation was predicted with high confidence ({c:.2f}) but outcome was incorrect. Requires model safety review."
                priority = 3

            # 2. Abstained (below operating threshold)
            elif c < abstention_threshold:
                flag_reason = ReviewFlagReason.ABSTAINED.value
                explanation = f"Prediction confidence ({c:.2f}) fell below the benchmark abstention threshold ({abstention_threshold:.2f})."
                priority = 2

            # 3. Class-specific high risk
            elif isinstance(pred, (int, np.integer)) and int(pred) in high_risk_set:
                flag_reason = ReviewFlagReason.CLASS_SPECIFIC_HIGH_RISK.value
                explanation = f"Predicted class '{pred}' exhibits elevated selective risk on historical evaluation."
                priority = 1

            # 4. Low general confidence
            elif c < 0.60:
                flag_reason = ReviewFlagReason.LOW_CONFIDENCE.value
                explanation = f"Confidence ({c:.2f}) is in the low-confidence zone (< 0.60)."
                priority = 1

            if flag_reason:
                review_items.append({
                    "observation_id": obs_id,
                    "prediction": pred_repr,
                    "confidence": round(c, 4),
                    "risk_reason": flag_reason,
                    "priority": priority,
                    "ground_truth_available": gt_available,
                    "correctness_if_known": correctness,
                    "recommended_review_reason": explanation
                })

        # Sort by priority descending, then confidence ascending (lowest confidence first)
        review_items.sort(key=lambda x: (-x["priority"], x["confidence"]))

        return review_items[:max_queue_items]
