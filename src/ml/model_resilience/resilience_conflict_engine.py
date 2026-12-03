"""
Phase 38: Conflict Engine for AI Resilience & Recovery Intelligence.

Preserves explicit contradictions (e.g. metadata claims backup valid vs restore drill failed,
or documented RTO is 30m vs observed recovery time is 52m) without silently resolving them.
"""

import uuid
from typing import Dict, Any, List, Optional

from src.ml.model_resilience.resilience_schemas import ResilienceConflictRecord


class ResilienceConflictEngine:
    """Detects, registers, and tracks contradictions in resilience & recovery claims."""

    def __init__(self):
        self._conflicts: Dict[str, ResilienceConflictRecord] = {}

    def register_conflict(
        self,
        resilience_id: str,
        subject_type: str,
        subject_id: str,
        field: str,
        source_a: str,
        value_a: Any,
        source_b: str,
        value_b: Any,
    ) -> ResilienceConflictRecord:
        cid = f"CONF-RES-{uuid.uuid4().hex[:10]}"
        record = ResilienceConflictRecord(
            conflict_id=cid,
            resilience_id=resilience_id,
            subject_type=subject_type,
            subject_id=subject_id,
            field=field,
            source_a=source_a,
            value_a=value_a,
            source_b=source_b,
            value_b=value_b,
            resolution_status="UNRESOLVED",
        )
        self._conflicts[cid] = record
        return record

    def get_conflict(self, conflict_id: str) -> Optional[ResilienceConflictRecord]:
        return self._conflicts.get(conflict_id)

    def list_conflicts(self, resilience_id: Optional[str] = None) -> List[ResilienceConflictRecord]:
        if resilience_id:
            return [c for c in self._conflicts.values() if c.resilience_id == resilience_id]
        return list(self._conflicts.values())

    def resolve_conflict(
        self,
        conflict_id: str,
        owner: str,
        evidence_id: str,
        status: str = "RESOLVED_WITH_EVIDENCE",
    ) -> ResilienceConflictRecord:
        record = self._conflicts.get(conflict_id)
        if not record:
            raise KeyError(f"Conflict '{conflict_id}' not found.")
        record.resolution_status = status
        record.resolution_owner = owner
        record.resolution_evidence_id = evidence_id
        return record
