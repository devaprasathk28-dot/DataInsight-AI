"""
Phase 36: Responsible AI Intelligence Engine.

Synthesizes evidence across all 10 canonical Responsible AI dimensions:
FAIRNESS, TRANSPARENCY, EXPLAINABILITY, HUMAN_OVERSIGHT, PRIVACY,
SAFETY, ROBUSTNESS, ACCOUNTABILITY, MISUSE_RESISTANCE, ACCESSIBILITY.

CRITICAL INVARIANTS:
- Never collapse the 10 dimensions into a single universal Responsible AI score.
- Missing evaluations remain UNKNOWN.
- Human oversight cannot be automatically enforced.
"""

import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from src.ml.model_risk.risk_enums import (
    ResponsibleAIDimension,
    FairnessState,
    SecurityFindingState,
    HumanOversightState,
    RiskAcceptanceState,
)
from src.ml.model_risk.risk_schemas import ResponsibleAIReviewRecord


class ResponsibleAIEngine:
    """
    Orchestrates independent Responsible AI dimension assessments.
    """

    ALL_DIMENSIONS = [
        ResponsibleAIDimension.FAIRNESS,
        ResponsibleAIDimension.TRANSPARENCY,
        ResponsibleAIDimension.EXPLAINABILITY,
        ResponsibleAIDimension.HUMAN_OVERSIGHT,
        ResponsibleAIDimension.PRIVACY,
        ResponsibleAIDimension.SAFETY,
        ResponsibleAIDimension.ROBUSTNESS,
        ResponsibleAIDimension.ACCOUNTABILITY,
        ResponsibleAIDimension.MISUSE_RESISTANCE,
        ResponsibleAIDimension.ACCESSIBILITY,
    ]

    @classmethod
    def evaluate_responsible_ai(
        cls,
        risk_id: str,
        reviewer: str,
        decision: RiskAcceptanceState,
        decision_reason: str,
        model_id: Optional[str] = None,
        dimensions_data: Optional[Dict[ResponsibleAIDimension, Dict[str, Any]]] = None,
        fairness_state: FairnessState = FairnessState.UNKNOWN,
        security_state: SecurityFindingState = SecurityFindingState.UNKNOWN,
        human_oversight_state: HumanOversightState = HumanOversightState.UNKNOWN,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        next_review_date: Optional[str] = None
    ) -> ResponsibleAIReviewRecord:
        """
        Constructs a validated ResponsibleAIReviewRecord.
        """
        dims = dimensions_data or {}
        # Ensure all 10 dimensions are represented explicitly
        for dim in cls.ALL_DIMENSIONS:
            if dim not in dims:
                dims[dim] = {
                    "status": "UNKNOWN",
                    "evidence_attached": False,
                    "notes": "No explicit empirical evaluation recorded."
                }

        review_id = f"RAI-{uuid.uuid4().hex[:8].upper()}"
        return ResponsibleAIReviewRecord(
            review_id=review_id,
            risk_id=risk_id,
            model_id=model_id,
            dimensions_evaluated=dims,
            fairness_state=fairness_state,
            security_state=security_state,
            human_oversight_state=human_oversight_state,
            reviewer=reviewer,
            decision=decision,
            decision_reason=decision_reason,
            evidence_acknowledged=evidence_acknowledged or [],
            unknowns_acknowledged=unknowns_acknowledged or [],
            conflicts_acknowledged=conflicts_acknowledged or [],
            conditions=conditions or [],
            review_date=datetime.now(timezone.utc).isoformat(),
            next_review_date=next_review_date
        )
