"""Phase 40: Operational Plan Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import OperationalPlanState
from src.ml.model_operations.operation_schemas import OperationalPlanRecord


class OperationalPlanEngine:
    """Manages operational response plan structures derived from authorized P39 human decisions."""

    @staticmethod
    def create_plan(
        plan_id: str,
        title: str,
        crisis_id: Optional[str] = None,
        decision_id: Optional[str] = None,
        description: str = "",
        state: OperationalPlanState = OperationalPlanState.DRAFT,
        incident_commander: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> OperationalPlanRecord:
        return OperationalPlanRecord(
            plan_id=plan_id,
            crisis_id=crisis_id,
            decision_id=decision_id,
            title=title,
            description=description,
            state=state,
            incident_commander=incident_commander,
            tags=tags or [],
        )

    @staticmethod
    def update_plan_state(plan: OperationalPlanRecord, new_state: OperationalPlanState) -> OperationalPlanRecord:
        plan.state = new_state
        return plan
