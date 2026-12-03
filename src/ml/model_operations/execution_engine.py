"""Phase 40: Execution Engine (Telemetry & Execution Evidence Capture)."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import TaskState
from src.ml.model_operations.operation_schemas import ExecutionRecord


class ExecutionEngine:
    """Records externally performed execution evidence (NEVER executes autonomous operations)."""

    @staticmethod
    def record_execution(
        task_id: str,
        executor_name: str,
        executor_role: str,
        authorization_id: Optional[str] = None,
        raw_output: Optional[str] = None,
        observed_state: str = "REPORTED_COMPLETED",
        state: TaskState = TaskState.COMPLETED,
        completed_at: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
    ) -> ExecutionRecord:
        return ExecutionRecord(
            task_id=task_id,
            executor_name=executor_name,
            executor_role=executor_role,
            authorization_id=authorization_id,
            raw_output=raw_output,
            observed_state=observed_state,
            state=state,
            completed_at=completed_at,
            evidence_ids=evidence_ids or [],
            limitations=limitations or [],
        )
