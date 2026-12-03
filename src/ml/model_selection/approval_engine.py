"""
Phase 30: Approval Workflow Engine.

Manages explicit human approval, review, conditional approvals, and revocations.
CRITICAL INVARIANTS:
- A selection must never automatically become approved.
- Approval requires an existing human selection decision.
- Approval conditions are explicit and traceable.
- Revoked approvals remain permanently in history (never overwritten).
"""

from typing import Dict, Any, List, Optional
import uuid
from datetime import datetime, timezone

from src.ml.model_selection.selection_enums import (
    ApprovalStatus,
    SelectionStatus,
)
from src.ml.model_selection.selection_schemas import (
    ApprovalCondition,
    ApprovalHistoryRecord,
    ModelSelectionRecord,
)


class ApprovalEngine:
    """
    State machine and controller for model selection approvals.
    """

    @staticmethod
    def request_approval(
        record: ModelSelectionRecord,
        requester: str,
        comment: str = "Requesting governance review for selected model",
    ) -> ApprovalHistoryRecord:
        """
        Submits a selected model for governance review.
        """
        if record.selection_status != SelectionStatus.SELECTED:
            raise ValueError(f"Cannot request approval for model in status '{record.selection_status}'. Must be SELECTED.")
        if not record.human_decision:
            raise ValueError("Cannot request approval without a recorded human selection decision.")
        if not requester or not requester.strip():
            raise ValueError("Requester cannot be empty.")

        return ApprovalHistoryRecord(
            record_id=str(uuid.uuid4()),
            selection_id=record.selection_id,
            action="REQUESTED",
            reviewer=requester.strip(),
            status=ApprovalStatus.PENDING_REVIEW,
            comment=comment,
            conditions=[],
            timestamp=datetime.now(timezone.utc).isoformat(),
            evidence_snapshot_id=record.snapshot_id or "",
        )

    @staticmethod
    def start_review(
        record: ModelSelectionRecord,
        reviewer: str,
        comment: str = "Review in progress",
    ) -> ApprovalHistoryRecord:
        """
        Transitions approval to UNDER_REVIEW.
        """
        if record.approval_status not in (ApprovalStatus.PENDING_REVIEW, ApprovalStatus.NOT_REQUESTED):
            raise ValueError(f"Cannot start review from status '{record.approval_status}'.")
        if not reviewer or not reviewer.strip():
            raise ValueError("Reviewer cannot be empty.")

        return ApprovalHistoryRecord(
            record_id=str(uuid.uuid4()),
            selection_id=record.selection_id,
            action="REVIEWED",
            reviewer=reviewer.strip(),
            status=ApprovalStatus.UNDER_REVIEW,
            comment=comment,
            conditions=[],
            timestamp=datetime.now(timezone.utc).isoformat(),
            evidence_snapshot_id=record.snapshot_id or "",
        )

    @staticmethod
    def approve(
        record: ModelSelectionRecord,
        reviewer: str,
        comment: str,
        conditions: Optional[List[ApprovalCondition]] = None,
    ) -> ApprovalHistoryRecord:
        """
        Approves or conditionally approves a selected model.
        """
        if record.selection_status != SelectionStatus.SELECTED:
            raise ValueError(f"Cannot approve model in status '{record.selection_status}'. Must be SELECTED.")
        if not reviewer or not reviewer.strip():
            raise ValueError("Reviewer cannot be empty.")
        if not comment or not comment.strip():
            raise ValueError("Approval comment/rationale cannot be empty.")

        conditions = conditions or []
        final_status = ApprovalStatus.APPROVED_WITH_CONDITIONS if len(conditions) > 0 else ApprovalStatus.APPROVED
        action = "CONDITIONAL_APPROVED" if len(conditions) > 0 else "APPROVED"

        return ApprovalHistoryRecord(
            record_id=str(uuid.uuid4()),
            selection_id=record.selection_id,
            action=action,
            reviewer=reviewer.strip(),
            status=final_status,
            comment=comment.strip(),
            conditions=conditions,
            timestamp=datetime.now(timezone.utc).isoformat(),
            evidence_snapshot_id=record.snapshot_id or "",
        )

    @staticmethod
    def reject(
        record: ModelSelectionRecord,
        reviewer: str,
        reason: str,
    ) -> ApprovalHistoryRecord:
        """
        Rejects approval for a selected model.
        """
        if not reviewer or not reviewer.strip():
            raise ValueError("Reviewer cannot be empty.")
        if not reason or not reason.strip():
            raise ValueError("Rejection reason cannot be empty.")

        return ApprovalHistoryRecord(
            record_id=str(uuid.uuid4()),
            selection_id=record.selection_id,
            action="REJECTED",
            reviewer=reviewer.strip(),
            status=ApprovalStatus.REJECTED,
            comment=reason.strip(),
            conditions=[],
            timestamp=datetime.now(timezone.utc).isoformat(),
            evidence_snapshot_id=record.snapshot_id or "",
        )

    @staticmethod
    def revoke(
        record: ModelSelectionRecord,
        actor: str,
        reason: str,
    ) -> ApprovalHistoryRecord:
        """
        Revokes a previously granted approval. History is permanently preserved.
        """
        if not actor or not actor.strip():
            raise ValueError("Actor revoking approval cannot be empty.")
        if not reason or not reason.strip():
            raise ValueError("Revocation reason cannot be empty.")

        return ApprovalHistoryRecord(
            record_id=str(uuid.uuid4()),
            selection_id=record.selection_id,
            action="REVOKED",
            reviewer=actor.strip(),
            status=ApprovalStatus.REVOKED,
            comment=reason.strip(),
            conditions=[],
            timestamp=datetime.now(timezone.utc).isoformat(),
            evidence_snapshot_id=record.snapshot_id or "",
        )
