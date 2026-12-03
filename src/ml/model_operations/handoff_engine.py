"""Phase 40: Operational Handoff Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_schemas import OperationalHandoffRecord


class OperationalHandoffEngine:
    """Coordinates and records explicit responsibility transfers across teams and shifts."""

    @staticmethod
    def initiate_handoff(
        plan_id: str,
        from_party: str,
        to_party: str,
        transferred_items: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> OperationalHandoffRecord:
        return OperationalHandoffRecord(
            plan_id=plan_id,
            from_party=from_party,
            to_party=to_party,
            transferred_items=transferred_items or [],
            conditions=conditions or [],
            evidence_ids=evidence_ids or [],
        )

    @staticmethod
    def accept_handoff(
        handoff: OperationalHandoffRecord,
        accepted_at: Optional[str] = None,
    ) -> OperationalHandoffRecord:
        from datetime import datetime, timezone
        handoff.acknowledged_by_recipient = True
        handoff.accepted_at = accepted_at or datetime.now(timezone.utc).isoformat()
        return handoff
