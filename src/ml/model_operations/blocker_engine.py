"""Phase 40: Operational Blocker Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import BlockerType, BlockerStatus
from src.ml.model_operations.operation_schemas import OperationalBlockerRecord


class OperationalBlockerEngine:
    """Classifies, tracks, and manages operational blockers preventing task completion."""

    @staticmethod
    def record_blocker(
        plan_id: str,
        description: str,
        task_id: Optional[str] = None,
        blocker_type: BlockerType = BlockerType.TECHNICAL,
        severity: str = "HIGH",
        status: BlockerStatus = BlockerStatus.OPEN,
        mitigation: Optional[str] = None,
        mitigation_owner: Optional[str] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalBlockerRecord:
        return OperationalBlockerRecord(
            plan_id=plan_id,
            task_id=task_id,
            blocker_type=blocker_type,
            description=description,
            severity=severity,
            status=status,
            mitigation=mitigation,
            mitigation_owner=mitigation_owner,
            evidence_ids=evidence_ids or [],
        )

    @staticmethod
    def resolve_blocker(
        blocker: OperationalBlockerRecord,
        resolution_notes: str,
        resolved_at: Optional[str] = None,
    ) -> OperationalBlockerRecord:
        from datetime import datetime, timezone
        blocker.status = BlockerStatus.RESOLVED
        blocker.mitigation = resolution_notes
        blocker.resolved_at = resolved_at or datetime.now(timezone.utc).isoformat()
        return blocker
