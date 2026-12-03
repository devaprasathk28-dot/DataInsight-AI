"""Phase 40: Operational Task Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import TaskState, TaskPriority
from src.ml.model_operations.operation_schemas import OperationalTaskRecord


class OperationalTaskEngine:
    """Manages atomic operational tasks, acceptance criteria, and reversibility procedures."""

    @staticmethod
    def create_task(
        plan_id: str,
        title: str,
        workstream_id: Optional[str] = None,
        description: str = "",
        state: TaskState = TaskState.PENDING,
        priority: TaskPriority = TaskPriority.MEDIUM,
        estimated_duration_minutes: Optional[int] = None,
        acceptance_criteria: Optional[List[str]] = None,
        is_reversible: bool = True,
        reversibility_procedure: Optional[str] = None,
    ) -> OperationalTaskRecord:
        return OperationalTaskRecord(
            plan_id=plan_id,
            workstream_id=workstream_id,
            title=title,
            description=description,
            state=state,
            priority=priority,
            estimated_duration_minutes=estimated_duration_minutes,
            acceptance_criteria=acceptance_criteria or [],
            is_reversible=is_reversible,
            reversibility_procedure=reversibility_procedure,
        )

    @staticmethod
    def update_task_state(task: OperationalTaskRecord, new_state: TaskState) -> OperationalTaskRecord:
        task.state = new_state
        return task
