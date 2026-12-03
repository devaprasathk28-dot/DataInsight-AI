"""Phase 39: Crisis Review & Formal Closure Engines."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import ReviewDecision, ClosureState
from src.ml.model_crisis.crisis_schemas import CrisisReviewRecord, CrisisClosureRecord


class CrisisReviewEngine:
    """Records human governance reviews. No automated crisis review or closure."""

    @staticmethod
    def record_review(
        crisis_id: str,
        reviewer: str,
        decision: ReviewDecision,
        rationale: str,
        conditions: Optional[List[str]] = None,
        unknowns: Optional[List[str]] = None,
        conflicts: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisReviewRecord:
        """Records a human review."""
        review_id = f"rev-cr-{uuid.uuid4().hex[:8]}"
        return CrisisReviewRecord(
            review_id=review_id,
            crisis_id=crisis_id,
            reviewer=reviewer,
            decision=decision,
            rationale=rationale,
            conditions=conditions or [],
            unknowns=unknowns or [],
            conflicts=conflicts or [],
            evidence_ids=evidence_ids or [],
        )


class CrisisClosureEngine:
    """Formal crisis closure verification. Service recovery != crisis closure."""

    @staticmethod
    def close_crisis(
        crisis_id: str,
        closed_by: str,
        rationale: str,
        state: ClosureState = ClosureState.CLOSED,
        is_service_recovered: bool = True,
        is_impact_stabilized: bool = True,
        is_monitoring_continuing: bool = True,
        post_crisis_action_items: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisClosureRecord:
        """Records formal crisis closure."""
        closure_id = f"cls-cr-{uuid.uuid4().hex[:8]}"
        return CrisisClosureRecord(
            closure_id=closure_id,
            crisis_id=crisis_id,
            state=state,
            closed_by=closed_by,
            rationale=rationale,
            is_service_recovered=is_service_recovered,
            is_impact_stabilized=is_impact_stabilized,
            is_monitoring_continuing=is_monitoring_continuing,
            post_crisis_action_items=post_crisis_action_items or [],
            evidence_ids=evidence_ids or [],
        )
