"""Phase 33: Acceptance Criteria Engine.

Evaluates individual predefined acceptance criteria without hidden thresholds or auto-pass.
"""

from typing import Any, List, Optional
import uuid

from src.ml.model_validation.validation_enums import CriterionStatus
from src.ml.model_validation.validation_schemas import AcceptanceCriterion


class AcceptanceCriteriaEngine:
    """Evaluates declarative acceptance criteria against observed measurements."""

    @staticmethod
    def create_criterion(
        name: str,
        description: str,
        metric_name: str,
        operator: str,
        threshold_value: Any,
        tolerance: Optional[float] = None,
        is_blocking: bool = True,
    ) -> AcceptanceCriterion:
        """Constructs an unassessed acceptance criterion."""
        return AcceptanceCriterion(
            criterion_id=str(uuid.uuid4()),
            name=name,
            description=description,
            metric_name=metric_name,
            operator=operator,
            threshold_value=threshold_value,
            tolerance=tolerance,
            is_blocking=is_blocking,
            status=CriterionStatus.UNKNOWN,
        )

    @staticmethod
    def evaluate_criterion(
        criterion: AcceptanceCriterion,
        observed_value: Optional[Any],
    ) -> AcceptanceCriterion:
        """Evaluates criterion against observed value."""
        if observed_value is None or observed_value == "UNKNOWN":
            criterion.status = CriterionStatus.UNKNOWN
            criterion.observed_value = "UNKNOWN"
            criterion.evaluation_rationale = f"Telemetry measurement for '{criterion.metric_name}' is missing."
            return criterion

        criterion.observed_value = observed_value

        try:
            val = float(observed_value)
            thresh = float(criterion.threshold_value)
            tol = criterion.tolerance or 0.0

            if criterion.operator == ">=":
                if val >= (thresh - tol):
                    criterion.status = CriterionStatus.SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} >= threshold {thresh}"
                else:
                    criterion.status = CriterionStatus.NOT_SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} < threshold {thresh}"
            elif criterion.operator == "<=":
                if val <= (thresh + tol):
                    criterion.status = CriterionStatus.SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} <= threshold {thresh}"
                else:
                    criterion.status = CriterionStatus.NOT_SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} > threshold {thresh}"
            elif criterion.operator == ">":
                if val > thresh:
                    criterion.status = CriterionStatus.SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} > threshold {thresh}"
                else:
                    criterion.status = CriterionStatus.NOT_SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} <= threshold {thresh}"
            elif criterion.operator == "==":
                if abs(val - thresh) <= tol:
                    criterion.status = CriterionStatus.SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} == threshold {thresh}"
                else:
                    criterion.status = CriterionStatus.NOT_SATISFIED
                    criterion.evaluation_rationale = f"Observed {val} != threshold {thresh}"
            else:
                criterion.status = CriterionStatus.UNKNOWN
                criterion.evaluation_rationale = f"Unsupported numerical operator: {criterion.operator}"
        except (ValueError, TypeError):
            # Non-numeric comparison
            if criterion.operator == "==":
                if str(observed_value) == str(criterion.threshold_value):
                    criterion.status = CriterionStatus.SATISFIED
                    criterion.evaluation_rationale = f"Observed string match: {observed_value}"
                else:
                    criterion.status = CriterionStatus.NOT_SATISFIED
                    criterion.evaluation_rationale = f"Observed {observed_value} != {criterion.threshold_value}"
            else:
                criterion.status = CriterionStatus.UNKNOWN
                criterion.evaluation_rationale = "Non-numeric comparison failed."

        return criterion
