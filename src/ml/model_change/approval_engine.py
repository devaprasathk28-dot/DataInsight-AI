"""Phase 32: Change Approval Engine.

Enforces human-in-the-loop decision boundaries for Model Change Requests.
Automatic approval is strictly prohibited.
"""

from typing import List, Optional
from datetime import datetime, timezone
import uuid

from src.ml.model_change.change_enums import ChangeApprovalStatus
from src.ml.model_change.change_schemas import ChangeApprovalDecision


class ChangeApprovalEngine:
    """Manages human review and approval records for model change requests."""

    @staticmethod
    def create_pending_approval_request() -> ChangeApprovalDecision:
        """Creates a pending human approval placeholder."""
        return ChangeApprovalDecision(
            decision_id=str(uuid.uuid4()),
            status=ChangeApprovalStatus.PENDING,
            decision_maker=None,
            decision_timestamp=None,
            rationale="Awaiting formal human review and sign-off.",
            acknowledged_risks=[],
            acknowledged_unknowns=[],
        )

    @staticmethod
    def record_human_decision(
        decision: ChangeApprovalStatus,
        decision_maker: str,
        rationale: str,
        acknowledged_risks: Optional[List[str]] = None,
        acknowledged_unknowns: Optional[List[str]] = None,
    ) -> ChangeApprovalDecision:
        """Records an explicit human decision. Automatic approval is rejected."""
        if not decision_maker or decision_maker.strip() == "":
            raise ValueError("Human decision maker must be explicitly specified.")

        if decision == ChangeApprovalStatus.NOT_REQUESTED:
            raise ValueError("Cannot record a completed decision with NOT_REQUESTED status.")

        return ChangeApprovalDecision(
            decision_id=str(uuid.uuid4()),
            status=decision,
            decision_maker=decision_maker.strip(),
            decision_timestamp=datetime.now(timezone.utc).isoformat(),
            rationale=rationale.strip(),
            acknowledged_risks=acknowledged_risks or [],
            acknowledged_unknowns=acknowledged_unknowns or [],
        )
