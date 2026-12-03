"""
Phase 36: Human Risk Review & Acceptance Engine.

Enforces human-in-the-loop review and structured risk acceptance workflows.
CRITICAL INVARIANTS:
- Risk acceptance is strictly HUMAN-ONLY (never automated by the system).
- Acceptance requires decision maker, reason, timestamp, acknowledged evidence, unknowns, and conflicts.
- Risk Acceptance != Deployment or Fleet Approval.
"""

from typing import List, Optional
from src.ml.model_risk.risk_enums import RiskAcceptanceState
from src.ml.model_risk.risk_schemas import ResponsibleAIReviewRecord
from src.ml.model_risk.responsible_ai_engine import ResponsibleAIEngine


class RiskReviewEngine:
    """
    Manages human risk reviews and validates acceptance completeness.
    """

    @classmethod
    def record_human_review(
        cls,
        risk_id: str,
        reviewer: str,
        decision: RiskAcceptanceState,
        decision_reason: str,
        model_id: Optional[str] = None,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        next_review_date: Optional[str] = None
    ) -> ResponsibleAIReviewRecord:
        """
        Records an explicit human review.
        """
        # Validate decision reason is non-empty
        if not decision_reason or len(decision_reason.strip()) < 5:
            raise ValueError("Human risk review requires a substantive decision_reason (>= 5 chars).")

        if not reviewer or len(reviewer.strip()) < 2:
            raise ValueError("Human risk review requires an explicit reviewer name/ID.")

        return ResponsibleAIEngine.evaluate_responsible_ai(
            risk_id=risk_id,
            reviewer=reviewer,
            decision=decision,
            decision_reason=decision_reason,
            model_id=model_id,
            evidence_acknowledged=evidence_acknowledged,
            unknowns_acknowledged=unknowns_acknowledged,
            conflicts_acknowledged=conflicts_acknowledged,
            conditions=conditions,
            next_review_date=next_review_date
        )
