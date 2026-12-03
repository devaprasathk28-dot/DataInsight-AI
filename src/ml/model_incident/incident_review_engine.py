"""
Phase 37: Incident Review Engine.

Enforces human oversight and review workflow on incidents.
CRITICAL INVARIANTS:
- Explicit review decision required.
- Reviewer must acknowledge relevant evidence, unknowns, and conflicts.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import IncidentReviewDecision
from src.ml.model_incident.incident_schemas import IncidentReviewRecord, utc_now_iso


class IncidentReviewEngine:
    """Manages human review submissions and decision histories."""

    def __init__(self):
        self._reviews: Dict[str, IncidentReviewRecord] = {}

    def submit_review(
        self,
        incident_id: str,
        reviewer: str,
        decision: IncidentReviewDecision,
        reason: str,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
        follow_up: Optional[List[str]] = None,
    ) -> IncidentReviewRecord:
        """Records a structured human review decision."""
        review_id = f"rev-inc-{uuid.uuid4().hex[:8]}"
        record = IncidentReviewRecord(
            review_id=review_id,
            incident_id=incident_id,
            reviewer=reviewer,
            reviewed_at=utc_now_iso(),
            decision=decision,
            reason=reason,
            evidence_acknowledged=evidence_acknowledged or [],
            unknowns_acknowledged=unknowns_acknowledged or [],
            conflicts_acknowledged=conflicts_acknowledged or [],
            conditions=conditions or [],
            follow_up=follow_up or [],
        )
        self._reviews[review_id] = record
        return record

    def get_reviews_for_incident(self, incident_id: str) -> List[IncidentReviewRecord]:
        return [r for r in self._reviews.values() if r.incident_id == incident_id]

    def get_all_reviews(self) -> List[IncidentReviewRecord]:
        return list(self._reviews.values())
