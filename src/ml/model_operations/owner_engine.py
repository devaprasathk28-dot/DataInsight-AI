"""Phase 40: Task Owner Engine."""

from typing import Optional
from src.ml.model_operations.operation_enums import OwnerType, OwnerAssignmentState
from src.ml.model_operations.operation_schemas import TaskOwnerRecord


class TaskOwnerEngine:
    """Manages explicit human, team, and role task assignments without guessing authority."""

    @staticmethod
    def assign_owner(
        task_id: str,
        name: str,
        identifier: str,
        owner_type: OwnerType = OwnerType.PERSON,
        email: Optional[str] = None,
        role_description: Optional[str] = None,
        assignment_state: OwnerAssignmentState = OwnerAssignmentState.CONFIRMED,
        assigned_by: Optional[str] = None,
    ) -> TaskOwnerRecord:
        return TaskOwnerRecord(
            task_id=task_id,
            name=name,
            identifier=identifier,
            owner_type=owner_type,
            email=email,
            role_description=role_description,
            assignment_state=assignment_state,
            assigned_by=assigned_by,
        )
