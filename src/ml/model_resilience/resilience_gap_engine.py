"""
Phase 38: Resilience Gap Engine.

CRITICAL INVARIANT:
- A resilience gap is an informational finding requiring human review.
- It is NOT automatically a confirmed operational failure.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_enums import ResilienceGapCategory
from src.ml.model_resilience.resilience_schemas import ResilienceGapRecord


class ResilienceGapEngine:
    """Identifies and catalogues recovery preparedness gaps, single points of failure, and missing tests."""

    def __init__(self):
        self._gaps: Dict[str, ResilienceGapRecord] = {}

    def register_gap(
        self,
        resilience_id: str,
        category: ResilienceGapCategory,
        title: str,
        description: str,
        linked_scenario_ids: Optional[List[str]] = None,
        linked_dependency_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        severity: str = "MEDIUM",
    ) -> ResilienceGapRecord:
        gid = f"GAP-RES-{uuid.uuid4().hex[:10]}"
        record = ResilienceGapRecord(
            gap_id=gid,
            resilience_id=resilience_id,
            category=category,
            title=title,
            description=description,
            linked_scenario_ids=linked_scenario_ids or [],
            linked_dependency_ids=linked_dependency_ids or [],
            evidence_ids=evidence_ids or [],
            severity=severity,
        )
        self._gaps[gid] = record
        return record

    def get_gap(self, gap_id: str) -> Optional[ResilienceGapRecord]:
        return self._gaps.get(gap_id)

    def list_gaps(self, resilience_id: Optional[str] = None) -> List[ResilienceGapRecord]:
        if resilience_id:
            return [g for g in self._gaps.values() if g.resilience_id == resilience_id]
        return list(self._gaps.values())
