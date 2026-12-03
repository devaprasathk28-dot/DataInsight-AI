"""
Phase 37: Incident Conflict Engine.

Preserves contradictory incident evidence, timeline claims, harm reports, or causal hypotheses
without automatic resolution or forced averaging.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_schemas import IncidentConflictRecord, utc_now_iso


class IncidentConflictEngine:
    """Detects, records, and queries contradictions in incident assessments."""

    def __init__(self):
        self._conflicts: Dict[str, IncidentConflictRecord] = {}

    def register_conflict(
        self,
        subject_id: str,
        field: str = "general_finding",
        source_a: str = "",
        value_a: Any = None,
        source_b: str = "",
        value_b: Any = None,
        claim_a: Optional[str] = None,
        claim_b: Optional[str] = None,
        evidence_ids_a: Optional[List[str]] = None,
        evidence_ids_b: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentConflictRecord:
        """Explicitly documents a contradiction between two sources/observations."""
        conflict_id = f"cnf-{uuid.uuid4().hex[:8]}"
        conflict = IncidentConflictRecord(
            conflict_id=conflict_id,
            subject_id=subject_id,
            field=field,
            source_a=source_a,
            value_a=value_a if value_a is not None else claim_a,
            source_b=source_b,
            value_b=value_b if value_b is not None else claim_b,
            claim_a=claim_a or (str(value_a) if value_a is not None else ""),
            claim_b=claim_b or (str(value_b) if value_b is not None else ""),
            evidence_ids_a=evidence_ids_a or [],
            evidence_ids_b=evidence_ids_b or [],
            detected_at=utc_now_iso(),
            resolution_status="UNRESOLVED",
            resolution_strategy="PRESERVED",
            resolution_owner=None,
            resolution_evidence=None,
            metadata=metadata or {},
        )
        self._conflicts[conflict_id] = conflict
        return conflict

    def record_conflict(
        self,
        subject_id: str,
        claim_a: Optional[str] = None,
        claim_b: Optional[str] = None,
        source_a: str = "",
        source_b: str = "",
        field: str = "general_finding",
        value_a: Any = None,
        value_b: Any = None,
        evidence_ids_a: Optional[List[str]] = None,
        evidence_ids_b: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentConflictRecord:
        """Convenience alias for recording conflicting claims."""
        return self.register_conflict(
            subject_id=subject_id,
            field=field,
            source_a=source_a,
            value_a=value_a,
            source_b=source_b,
            value_b=value_b,
            claim_a=claim_a,
            claim_b=claim_b,
            evidence_ids_a=evidence_ids_a,
            evidence_ids_b=evidence_ids_b,
            metadata=metadata,
        )

    def list_conflicts_for_subject(self, subject_id: str) -> List[IncidentConflictRecord]:
        """Returns all conflicts associated with an incident or entity."""
        return [c for c in self._conflicts.values() if c.subject_id == subject_id]

    def resolve_conflict_by_human(
        self,
        conflict_id: str,
        owner: str,
        resolution_evidence: str,
        resolution_decision: str,
    ) -> Optional[IncidentConflictRecord]:
        """Manually records a human resolution without overwriting historical conflict details."""
        if conflict_id not in self._conflicts:
            return None
        existing = self._conflicts[conflict_id]
        updated = existing.model_copy(
            update={
                "resolution_status": f"RESOLVED: {resolution_decision}",
                "resolution_owner": owner,
                "resolution_evidence": resolution_evidence,
            }
        )
        self._conflicts[conflict_id] = updated
        return updated

    def get_all_conflicts(self) -> List[IncidentConflictRecord]:
        return list(self._conflicts.values())
