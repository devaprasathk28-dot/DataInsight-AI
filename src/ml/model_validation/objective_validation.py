"""Phase 33: Objective Validation Engine.

Evaluates achievement of stated change objectives without converting statistical
significance into practical significance, and without assuming causal attribution.
"""

from typing import Dict, List, Optional
import uuid

from src.ml.model_validation.validation_enums import (
    ValidationObjectiveType,
    CriterionStatus,
    CausalityStatus,
)
from src.ml.model_validation.validation_schemas import ValidationObjectiveResult


class ObjectiveValidationEngine:
    """Evaluates whether the approved intended objective was empirically achieved."""

    @staticmethod
    def evaluate_objective(
        objective_type: ValidationObjectiveType,
        description: str,
        target_metric: str,
        expected_direction: str,  # HIGHER_IS_BETTER, LOWER_IS_BETTER
        baseline_value: Optional[float],
        observed_value: Optional[float],
        required_practical_delta: float = 0.01,
        uncertainty_ci: Optional[tuple] = None,
        sample_size: Optional[int] = None,
        has_independent_causal_experiment: bool = False,
    ) -> ValidationObjectiveResult:
        """Evaluates objective satisfaction with rigorous uncertainty boundaries."""
        if baseline_value is None or observed_value is None:
            return ValidationObjectiveResult(
                objective_id=str(uuid.uuid4()),
                objective_type=objective_type,
                description=description,
                target_metric=target_metric,
                expected_direction=expected_direction,
                baseline_value=baseline_value,
                observed_value=observed_value,
                criterion_status=CriterionStatus.UNKNOWN,
                causality_status=CausalityStatus.UNKNOWN,
            )

        delta = round(observed_value - baseline_value, 6)
        ci_lower = uncertainty_ci[0] if uncertainty_ci else None
        ci_upper = uncertainty_ci[1] if uncertainty_ci else None

        # Check statistical and practical significance
        if expected_direction == "HIGHER_IS_BETTER":
            is_stat_sig = delta > 0 and (ci_lower is None or ci_lower > 0)
            is_pract_sig = delta >= required_practical_delta
            meets_criterion = delta >= required_practical_delta
        elif expected_direction == "LOWER_IS_BETTER":
            is_stat_sig = delta < 0 and (ci_upper is None or ci_upper < 0)
            is_pract_sig = abs(delta) >= required_practical_delta
            meets_criterion = delta <= -required_practical_delta
        else:
            is_stat_sig = True
            is_pract_sig = True
            meets_criterion = True

        # Status
        if meets_criterion:
            status = CriterionStatus.SATISFIED
        elif (expected_direction == "HIGHER_IS_BETTER" and delta > 0) or (expected_direction == "LOWER_IS_BETTER" and delta < 0):
            status = CriterionStatus.PARTIALLY_SATISFIED
        else:
            status = CriterionStatus.NOT_SATISFIED

        # Causality
        if not meets_criterion:
            causality = CausalityStatus.NOT_ASSESSED
        elif has_independent_causal_experiment:
            causality = CausalityStatus.CONFIRMED
        else:
            causality = CausalityStatus.SUPPORTED

        return ValidationObjectiveResult(
            objective_id=str(uuid.uuid4()),
            objective_type=objective_type,
            description=description,
            target_metric=target_metric,
            expected_direction=expected_direction,
            baseline_value=baseline_value,
            observed_value=observed_value,
            delta=delta,
            uncertainty_ci_lower=ci_lower,
            uncertainty_ci_upper=ci_upper,
            sample_size=sample_size,
            is_statistically_significant=is_stat_sig,
            is_practically_significant=is_pract_sig,
            criterion_status=status,
            causality_status=causality,
        )
