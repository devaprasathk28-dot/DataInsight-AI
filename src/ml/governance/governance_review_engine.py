"""Phase 35: Governance Review Engine.

Records explicit human governance review decisions with acknowledged unknowns and conflicts.
Strict Architectural Boundary:
  Governance reviews are human governance audits and NEVER replace P30 model approvals.
"""

from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

from src.ml.governance.governance_enums import ReviewDecision
from src.ml.governance.governance_schemas import GovernanceReviewRecord


class GovernanceReviewEngine:
    """Records attested human governance reviews and auditor decisions."""

    @staticmethod
    def record_review(
        subject_id: str,
        reviewer: str,
        decision: ReviewDecision,
        reason: str,
        reviewer_role: str = "GOVERNANCE_OFFICER",
        review_type: str = "PERIODIC_GOVERNANCE_REVIEW",
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        follow_up_required: bool = False,
        next_review_due: Optional[str] = None,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> GovernanceReviewRecord:
        """Constructs an attested human governance review record."""
        if not subject_id or not str(subject_id).strip():
            raise ValueError("subject_id must be provided.")
        if not reviewer or not str(reviewer).strip():
            raise ValueError("reviewer must be provided.")
        if not reason or not str(reason).strip():
            raise ValueError("reason must be provided.")

        return GovernanceReviewRecord(
            subject_id=subject_id.strip(),
            reviewer=reviewer.strip(),
            reviewer_role=reviewer_role.strip(),
            review_type=review_type.strip(),
            decision=decision,
            reason=reason.strip(),
            reviewed_at=datetime.now(timezone.utc).isoformat(),
            evidence_acknowledged=evidence_acknowledged or [],
            unknowns_acknowledged=unknowns_acknowledged or [],
            conflicts_acknowledged=conflicts_acknowledged or [],
            conditions=conditions or [],
            follow_up_required=follow_up_required,
            next_review_due=next_review_due,
            provenance=provenance or {},
        )
