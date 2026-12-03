"""
Phase 37: Corrective Action Engine.

Generates structured advisory action recommendations.
CRITICAL INVARIANT:
- Mitigation/Corrective Action Recommendation != Executed Remediation.
- All recommendations are purely advisory for human operators; automated execution is strictly prohibited.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import CorrectiveActionType, IncidentSeverity
from src.ml.model_incident.incident_schemas import CorrectiveActionRecommendationRecord, utc_now_iso


class CorrectiveActionEngine:
    """Produces advisory recommendations for human operator review."""

    def __init__(self):
        self._recommendations: Dict[str, CorrectiveActionRecommendationRecord] = {}

    def recommend_action(
        self,
        incident_id: str,
        action_type: CorrectiveActionType,
        title: str,
        rationale: str,
        priority: IncidentSeverity = IncidentSeverity.MEDIUM,
        evidence_ids: Optional[List[str]] = None,
    ) -> CorrectiveActionRecommendationRecord:
        """Formulates an advisory recommendation."""
        rec_id = f"rec-{uuid.uuid4().hex[:8]}"
        record = CorrectiveActionRecommendationRecord(
            recommendation_id=rec_id,
            incident_id=incident_id,
            action_type=action_type,
            title=title,
            rationale=rationale,
            priority=priority,
            is_executed=False,
            evidence_ids=evidence_ids or [],
            created_at=utc_now_iso(),
        )
        self._recommendations[rec_id] = record
        return record

    def acknowledge_human_execution(
        self,
        recommendation_id: str,
        executor: str,
        execution_notes: str,
    ) -> Optional[CorrectiveActionRecommendationRecord]:
        """Records that a human operator executed the recommended corrective action."""
        if recommendation_id not in self._recommendations:
            return None
        existing = self._recommendations[recommendation_id]
        updated = existing.model_copy(
            update={
                "is_executed": True,
            }
        )
        self._recommendations[recommendation_id] = updated
        return updated

    def get_recommendations_for_incident(self, incident_id: str) -> List[CorrectiveActionRecommendationRecord]:
        return [r for r in self._recommendations.values() if r.incident_id == incident_id]

    def get_all_recommendations(self) -> List[CorrectiveActionRecommendationRecord]:
        return list(self._recommendations.values())
