"""Phase 33: Baseline Validation Engine.

Resolves and compares the approved baseline against actual release measurements.
Preserves UNKNOWN if no defensible baseline exists.
"""

from typing import Any, Dict, Optional, Tuple

from src.ml.model_validation.validation_enums import BaselineType, CriterionStatus


class BaselineValidationEngine:
    """Evaluates defensible baseline availability and calculates baseline deltas."""

    @staticmethod
    def resolve_baseline(
        baseline_type: BaselineType,
        baseline_version: Optional[str] = None,
        baseline_metrics: Optional[Dict[str, float]] = None,
    ) -> Tuple[bool, str, Dict[str, float]]:
        """Resolves baseline presence without inventing missing data."""
        if baseline_type == BaselineType.UNKNOWN or not baseline_version or not baseline_metrics:
            return False, "Baseline reference or metrics unrecorded. Status: UNKNOWN.", {}

        return True, f"Baseline established from {baseline_type.value} ({baseline_version}).", baseline_metrics

    @staticmethod
    def calculate_delta(
        baseline_value: Optional[float],
        observed_value: Optional[float],
    ) -> Tuple[Optional[float], CriterionStatus]:
        """Computes observed delta with strict non-binary fallback."""
        if baseline_value is None or observed_value is None:
            return None, CriterionStatus.UNKNOWN

        delta = round(observed_value - baseline_value, 6)
        return delta, CriterionStatus.SATISFIED
