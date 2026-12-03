"""Phase 39: Action Recommendations & Action Execution Engines."""

import uuid
from typing import List, Optional
from src.ml.model_crisis.crisis_enums import (
    ActionRecommendationType,
    AuthorityRole,
    ExecutionState,
)
from src.ml.model_crisis.crisis_schemas import (
    CrisisActionRecommendationRecord,
    CrisisActionExecutionRecord,
)


class CrisisActionRecommendationEngine:
    """Generates advisory recommendations. Recommendation != action execution."""

    @staticmethod
    def create_recommendation(
        crisis_id: str,
        recommendation_type: ActionRecommendationType,
        title: str,
        rationale: str,
        suggested_authority: AuthorityRole = AuthorityRole.INCIDENT_COMMANDER,
        prerequisites: Optional[List[str]] = None,
    ) -> CrisisActionRecommendationRecord:
        """Generates an advisory recommendation."""
        rec_id = f"rec-cr-{uuid.uuid4().hex[:8]}"
        return CrisisActionRecommendationRecord(
            recommendation_id=rec_id,
            crisis_id=crisis_id,
            recommendation_type=recommendation_type,
            title=title,
            rationale=rationale,
            suggested_authority=suggested_authority,
            prerequisites=prerequisites or [],
        )


class CrisisActionExecutionEngine:
    """Records real-world execution state. P39 only RECORDS execution evidence and NEVER executes response actions."""

    @staticmethod
    def record_execution(
        crisis_id: str,
        decision_id: str,
        action_name: str,
        executor: str,
        authorized_by: str,
        state: ExecutionState = ExecutionState.IN_PROGRESS,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        observed_result: Optional[str] = None,
        limitations: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> CrisisActionExecutionRecord:
        """Records physical execution evidence."""
        exec_id = f"exe-cr-{uuid.uuid4().hex[:8]}"
        return CrisisActionExecutionRecord(
            execution_id=exec_id,
            crisis_id=crisis_id,
            decision_id=decision_id,
            action_name=action_name,
            state=state,
            executor=executor,
            authorized_by=authorized_by,
            started_at=started_at,
            completed_at=completed_at,
            observed_result=observed_result,
            limitations=limitations or [],
            evidence_ids=evidence_ids or [],
        )
