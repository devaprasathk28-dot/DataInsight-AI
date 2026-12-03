"""Phase 40: Execution Authorization Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_schemas import ExecutionAuthorizationRecord


class ExecutionAuthorizationEngine:
    """Records explicit execution authorizations from human commanders."""

    @staticmethod
    def record_authorization(
        task_id: str,
        authorizer_name: str,
        authorizer_role: str,
        jurisdiction: str = "SYSTEM_OPERATIONS",
        scope_description: str = "",
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> ExecutionAuthorizationRecord:
        return ExecutionAuthorizationRecord(
            task_id=task_id,
            authorizer_name=authorizer_name,
            authorizer_role=authorizer_role,
            jurisdiction=jurisdiction,
            scope_description=scope_description,
            conditions=conditions or [],
            evidence_ids=evidence_ids or [],
        )
