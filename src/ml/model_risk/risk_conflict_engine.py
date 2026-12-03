"""
Phase 36: Risk Conflict Engine.

Preserves and tracks explicit contradictions across risk evidence, evaluations, and stakeholder decisions.
CRITICAL INVARIANTS:
- Contradictions are NEVER silently resolved or averaged out.
- Both statements and sources are preserved immutably.
"""

import uuid
from typing import Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_schemas import RiskConflictRecord


class RiskConflictEngine:
    """
    Detects, records, and manages risk conflicts.
    """

    @classmethod
    def record_conflict(
        cls,
        risk_id: str,
        conflict_type: str,
        source_a: str,
        source_b: str,
        statement_a: str,
        statement_b: str,
        resolved: bool = False,
        resolution_notes: Optional[str] = None
    ) -> RiskConflictRecord:
        """
        Creates an immutable RiskConflictRecord.
        """
        conflict_id = f"CNF-{uuid.uuid4().hex[:8].upper()}"
        return RiskConflictRecord(
            conflict_id=conflict_id,
            risk_id=risk_id,
            conflict_type=conflict_type,
            source_a=source_a,
            source_b=source_b,
            statement_a=statement_a,
            statement_b=statement_b,
            resolved=resolved,
            resolution_notes=resolution_notes,
            detected_at=datetime.now(timezone.utc).isoformat()
        )
