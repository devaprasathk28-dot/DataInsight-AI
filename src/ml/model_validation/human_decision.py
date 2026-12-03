"""Phase 33: Human Validation Decision Engine.

Enforces explicit auditable human decision recording.
Rejects empty reviewers or missing rationale. Prohibits automated approval.
"""

from typing import List, Optional
import uuid

from src.ml.model_validation.validation_enums import HumanDecisionOutcome
from src.ml.model_validation.validation_schemas import HumanValidationDecision


class ValidationHumanDecisionEngine:
    """Records auditable human governance decisions."""

    @staticmethod
    def create_pending_decision() -> HumanValidationDecision:
        """Initializes unreviewed decision placeholder."""
        return HumanValidationDecision(
            decision_id=str(uuid.uuid4()),
            decision_maker="UNASSIGNED",
            decision=HumanDecisionOutcome.NOT_DECIDED,
            reason="Awaiting formal human review.",
            is_valid=False,
        )

    @staticmethod
    def record_human_decision(
        decision: HumanDecisionOutcome,
        decision_maker: str,
        reason: str,
        acknowledged_findings: Optional[List[str]] = None,
        acknowledged_unknowns: Optional[List[str]] = None,
        acknowledged_risks: Optional[List[str]] = None,
    ) -> HumanValidationDecision:
        """Records an auditable human governance decision."""
        if not decision_maker or not decision_maker.strip():
            raise ValueError("Human validation decision rejected: decision_maker identity must be explicitly provided.")

        if not reason or not reason.strip():
            raise ValueError("Human validation decision rejected: explicit justification reason must be provided.")

        if decision == HumanDecisionOutcome.NOT_DECIDED:
            raise ValueError("Cannot record NOT_DECIDED as a definitive human governance outcome.")

        return HumanValidationDecision(
            decision_id=str(uuid.uuid4()),
            decision_maker=decision_maker.strip(),
            decision=decision,
            reason=reason.strip(),
            acknowledged_findings=acknowledged_findings or [],
            acknowledged_unknowns=acknowledged_unknowns or [],
            acknowledged_risks=acknowledged_risks or [],
            is_valid=True,
        )
