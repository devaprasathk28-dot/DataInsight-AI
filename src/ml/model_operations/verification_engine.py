"""Phase 40: Execution Verification Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import VerificationResult
from src.ml.model_operations.operation_schemas import ExecutionVerificationRecord


class ExecutionVerificationEngine:
    """Evaluates reported execution against explicit acceptance criteria and observed system state."""

    @staticmethod
    def record_verification(
        execution_id: str,
        task_id: str,
        verifier_name: str,
        verifier_role: str,
        criteria: str,
        expected_state: str,
        observed_state: str,
        result: VerificationResult = VerificationResult.PASS,
        discrepancies: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> ExecutionVerificationRecord:
        return ExecutionVerificationRecord(
            execution_id=execution_id,
            task_id=task_id,
            verifier_name=verifier_name,
            verifier_role=verifier_role,
            criteria=criteria,
            expected_state=expected_state,
            observed_state=observed_state,
            result=result,
            discrepancies=discrepancies or [],
            evidence_ids=evidence_ids or [],
        )
