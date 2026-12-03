"""
Phase 37: Incident Finding Engine.

Synthesizes advisory findings based on incident evidence, gaps, recurrence, and contradictions.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import IncidentFindingCategory, IncidentSeverity
from src.ml.model_incident.incident_schemas import IncidentFindingRecord, utc_now_iso


class IncidentFindingEngine:
    """Generates and indexes categorical incident findings."""

    def __init__(self):
        self._findings: Dict[str, IncidentFindingRecord] = {}

    def create_finding(
        self,
        incident_id: str,
        category: IncidentFindingCategory,
        title: str,
        description: str,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
    ) -> IncidentFindingRecord:
        """Creates an advisory incident finding."""
        finding_id = f"fnd-{uuid.uuid4().hex[:8]}"
        record = IncidentFindingRecord(
            finding_id=finding_id,
            incident_id=incident_id,
            category=category,
            title=title,
            description=description,
            severity=severity,
            evidence_ids=evidence_ids or [],
            created_at=utc_now_iso(),
        )
        self._findings[finding_id] = record
        return record

    def get_findings_for_incident(self, incident_id: str) -> List[IncidentFindingRecord]:
        return [f for f in self._findings.values() if f.incident_id == incident_id]

    def get_all_findings(self) -> List[IncidentFindingRecord]:
        return list(self._findings.values())
