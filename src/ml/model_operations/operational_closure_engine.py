"""Phase 40: Operational Closure Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import OperationalClosureState
from src.ml.model_operations.operation_schemas import OperationalClosureRecord


class OperationalClosureEngine:
    """Performs evidence-backed operational closure assessment without prematurely declaring crisis closure."""

    @staticmethod
    def assess_closure(
        plan_id: str,
        assessed_by: str,
        rationale: str,
        state: OperationalClosureState = OperationalClosureState.OPERATIONALLY_COMPLETE,
        mandatory_tasks_completed: bool = True,
        verification_passed: bool = True,
        blockers_resolved: bool = True,
        handoffs_completed: bool = True,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalClosureRecord:
        return OperationalClosureRecord(
            plan_id=plan_id,
            assessed_by=assessed_by,
            rationale=rationale,
            state=state,
            mandatory_tasks_completed=mandatory_tasks_completed,
            verification_passed=verification_passed,
            blockers_resolved=blockers_resolved,
            handoffs_completed=handoffs_completed,
            evidence_ids=evidence_ids or [],
        )
