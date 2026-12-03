"""
Phase 38: Human Governance Review Engine for Resilience & Recovery.

CRITICAL INVARIANTS:
- No automatic approval or certification of recovery readiness.
- Human reviewer must explicitly acknowledge evidence, unknowns, and conflicts.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import ResilienceReviewDecision
from src.ml.model_resilience.resilience_schemas import ResilienceReviewRecord


class ResilienceReviewEngine:
    """Manages human governance reviews of resilience and disaster recovery postures."""

    def __init__(self):
        self._reviews: Dict[str, ResilienceReviewRecord] = {}

    def record_review(
        self,
        resilience_id: str,
        reviewer: str,
        decision: ResilienceReviewDecision,
        rationale: str,
        evidence_acknowledged: Optional[List[str]] = None,
        unknowns_acknowledged: Optional[List[str]] = None,
        conflicts_acknowledged: Optional[List[str]] = None,
        conditions: Optional[List[str]] = None,
    ) -> ResilienceReviewRecord:
        rid = f"REV-RES-{uuid.uuid4().hex[:10]}"
        record = ResilienceReviewRecord(
            review_id=rid,
            resilience_id=resilience_id,
            reviewer=reviewer,
            decision=decision,
            rationale=rationale,
            evidence_acknowledged=evidence_acknowledged or [],
            unknowns_acknowledged=unknowns_acknowledged or [],
            conflicts_acknowledged=conflicts_acknowledged or [],
            conditions=conditions or [],
        )
        self._reviews[rid] = record
        return record

    def get_review(self, review_id: str) -> Optional[ResilienceReviewRecord]:
        return self._reviews.get(review_id)

    def list_reviews(self, resilience_id: Optional[str] = None) -> List[ResilienceReviewRecord]:
        if resilience_id:
            return [r for r in self._reviews.values() if r.resilience_id == resilience_id]
        return list(self._reviews.values())
