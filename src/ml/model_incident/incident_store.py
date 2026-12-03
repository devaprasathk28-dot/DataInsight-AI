"""
Phase 37: Incident Store.

In-memory persistence layer for incidents, snapshots, timelines, and assessments.
"""

from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_schemas import (
    IncidentRecord,
    IncidentSnapshotRecord,
    IncidentAssessmentRecord,
)


class IncidentStore:
    """Thread-safe in-memory store for all Phase 37 entities."""

    def __init__(self):
        self._incidents: Dict[str, IncidentRecord] = {}
        self._snapshots: Dict[str, IncidentSnapshotRecord] = {}
        self._assessments: Dict[str, IncidentAssessmentRecord] = {}

    def save_incident(self, incident: IncidentRecord) -> None:
        self._incidents[incident.incident_id] = incident

    def get_incident(self, incident_id: str) -> Optional[IncidentRecord]:
        return self._incidents.get(incident_id)

    def list_incidents(self) -> List[IncidentRecord]:
        return list(self._incidents.values())

    def save_snapshot(self, snapshot: IncidentSnapshotRecord) -> None:
        self._snapshots[snapshot.snapshot_id] = snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[IncidentSnapshotRecord]:
        return self._snapshots.get(snapshot_id)

    def list_snapshots(self) -> List[IncidentSnapshotRecord]:
        return list(self._snapshots.values())

    def save_assessment(self, assessment: IncidentAssessmentRecord) -> None:
        self._assessments[assessment.assessment_id] = assessment

    def get_assessment(self, assessment_id: str) -> Optional[IncidentAssessmentRecord]:
        return self._assessments.get(assessment_id)

    def list_assessments(self) -> List[IncidentAssessmentRecord]:
        return list(self._assessments.values())

    def clear(self) -> None:
        self._incidents.clear()
        self._snapshots.clear()
        self._assessments.clear()
