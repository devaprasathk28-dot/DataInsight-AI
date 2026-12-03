"""
Phase 38: Recovery Procedure & Runbook Engine.

CRITICAL INVARIANTS:
- Documented procedure != Executable procedure.
- Executable procedure != Tested procedure.
- Tested procedure != Universal recovery guarantee.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_schemas import RecoveryProcedureRecord


class RecoveryProcedureEngine:
    """Manages recovery runbooks, procedures, and executable verification."""

    def __init__(self):
        self._procedures: Dict[str, RecoveryProcedureRecord] = {}

    def register_procedure(
        self,
        resilience_id: str,
        title: str,
        steps: List[str],
        prerequisites: Optional[List[str]] = None,
        required_roles: Optional[List[str]] = None,
        estimated_duration_seconds: Optional[float] = None,
        automated_steps: Optional[List[str]] = None,
        manual_steps: Optional[List[str]] = None,
        version: str = "1.0.0",
        verified_executable: bool = False,
        evidence_ids: Optional[List[str]] = None,
    ) -> RecoveryProcedureRecord:
        pid = f"PROC-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryProcedureRecord(
            procedure_id=pid,
            resilience_id=resilience_id,
            title=title,
            steps=steps,
            prerequisites=prerequisites or [],
            required_roles=required_roles or [],
            estimated_duration_seconds=estimated_duration_seconds,
            automated_steps=automated_steps or [],
            manual_steps=manual_steps or [],
            version=version,
            verified_executable=verified_executable,
            evidence_ids=evidence_ids or [],
        )
        self._procedures[pid] = record
        return record

    def get_procedure(self, procedure_id: str) -> Optional[RecoveryProcedureRecord]:
        return self._procedures.get(procedure_id)

    def list_procedures(self, resilience_id: Optional[str] = None) -> List[RecoveryProcedureRecord]:
        if resilience_id:
            return [p for p in self._procedures.values() if p.resilience_id == resilience_id]
        return list(self._procedures.values())
