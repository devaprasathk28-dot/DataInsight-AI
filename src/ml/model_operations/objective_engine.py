"""Phase 40: Operational Objective Engine."""

from typing import Optional
from src.ml.model_operations.operation_enums import OperationalPlanState
from src.ml.model_operations.operation_schemas import OperationalObjectiveRecord


class OperationalObjectiveEngine:
    """Manages explicit operational objectives inherited from authorized decisions."""

    @staticmethod
    def create_objective(
        plan_id: str,
        title: str,
        description: str = "",
        source_decision_id: Optional[str] = None,
        target_metric: Optional[str] = None,
        target_value: Optional[str] = None,
        state: OperationalPlanState = OperationalPlanState.PLANNED,
    ) -> OperationalObjectiveRecord:
        return OperationalObjectiveRecord(
            plan_id=plan_id,
            title=title,
            description=description,
            source_decision_id=source_decision_id,
            target_metric=target_metric,
            target_value=target_value,
            state=state,
        )
