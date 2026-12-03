"""Phase 40: Operational Conflict & Discrepancy Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_schemas import OperationalConflictRecord


class OperationalConflictEngine:
    """Detects and explicitly tracks conflicting claims or contradictory evidence in operational coordination."""

    @staticmethod
    def detect_conflict(
        plan_id: str,
        topic: str,
        evidence_a_id: str,
        evidence_a_summary: str,
        evidence_b_id: str,
        evidence_b_summary: str,
        conflict_state: str = "OPEN",
    ) -> OperationalConflictRecord:
        """Records an explicit conflict without silently coercing either side."""
        return OperationalConflictRecord(
            plan_id=plan_id,
            topic=topic,
            evidence_a_id=evidence_a_id,
            evidence_a_summary=evidence_a_summary,
            evidence_b_id=evidence_b_id,
            evidence_b_summary=evidence_b_summary,
            conflict_state=conflict_state,
        )
