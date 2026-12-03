"""
Phase 38: Recovery Finding & Advisory Recommendation Engines.

CRITICAL INVARIANT:
- Recommendation != Executed action.
- Recommendations are strictly advisory and informational.
- P38 must never automatically execute recommendations.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import RecoveryRecommendationType
from src.ml.model_resilience.resilience_schemas import (
    RecoveryFindingRecord,
    RecoveryRecommendationRecord,
)


class RecoveryFindingEngine:
    """Synthesizes factual resilience findings from tests, evidence, and gap analyses."""

    def __init__(self):
        self._findings: Dict[str, RecoveryFindingRecord] = {}

    def create_finding(
        self,
        resilience_id: str,
        title: str,
        description: str,
        gap_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
    ) -> RecoveryFindingRecord:
        fid = f"FIND-REC-{uuid.uuid4().hex[:10]}"
        record = RecoveryFindingRecord(
            finding_id=fid,
            resilience_id=resilience_id,
            title=title,
            description=description,
            gap_ids=gap_ids or [],
            evidence_ids=evidence_ids or [],
        )
        self._findings[fid] = record
        return record

    def get_finding(self, finding_id: str) -> Optional[RecoveryFindingRecord]:
        return self._findings.get(finding_id)

    def list_findings(self, resilience_id: Optional[str] = None) -> List[RecoveryFindingRecord]:
        if resilience_id:
            return [f for f in self._findings.values() if f.resilience_id == resilience_id]
        return list(self._findings.values())


class RecoveryRecommendationEngine:
    """Formulates non-executable advisory recommendations."""

    def __init__(self):
        self._recommendations: Dict[str, RecoveryRecommendationRecord] = {}

    def formulate_recommendation(
        self,
        resilience_id: str,
        recommendation_type: RecoveryRecommendationType,
        title: str,
        rationale: str,
        linked_gap_ids: Optional[List[str]] = None,
        linked_finding_ids: Optional[List[str]] = None,
    ) -> RecoveryRecommendationRecord:
        rid = f"REC-ADV-{uuid.uuid4().hex[:10]}"
        record = RecoveryRecommendationRecord(
            recommendation_id=rid,
            resilience_id=resilience_id,
            recommendation_type=recommendation_type,
            title=title,
            rationale=rationale,
            linked_gap_ids=linked_gap_ids or [],
            linked_finding_ids=linked_finding_ids or [],
            advisory_only=True,
        )
        self._recommendations[rid] = record
        return record

    def get_recommendation(self, recommendation_id: str) -> Optional[RecoveryRecommendationRecord]:
        return self._recommendations.get(recommendation_id)

    def list_recommendations(self, resilience_id: Optional[str] = None) -> List[RecoveryRecommendationRecord]:
        if resilience_id:
            return [r for r in self._recommendations.values() if r.resilience_id == resilience_id]
        return list(self._recommendations.values())
