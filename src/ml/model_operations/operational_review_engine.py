"""Phase 40: Operational Review Engine."""

from typing import List, Optional
from src.ml.model_operations.operation_enums import OperationalReviewDecision
from src.ml.model_operations.operation_schemas import OperationalReviewRecord


class OperationalReviewEngine:
    """Records formal multi-stakeholder operational completion reviews."""

    @staticmethod
    def record_review(
        plan_id: str,
        reviewer: str,
        reviewer_role: str,
        decision: OperationalReviewDecision,
        rationale: str,
        evidence_ids: Optional[List[str]] = None,
        unknowns: Optional[List[str]] = None,
        conflicts: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
    ) -> OperationalReviewRecord:
        return OperationalReviewRecord(
            plan_id=plan_id,
            reviewer=reviewer,
            reviewer_role=reviewer_role,
            decision=decision,
            rationale=rationale,
            evidence_ids=evidence_ids or [],
            unknowns=unknowns or [],
            conflicts=conflicts or [],
            conditions=conditions or [],
        )
