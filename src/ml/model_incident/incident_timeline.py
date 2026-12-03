"""
Phase 37: Incident Timeline Engine.

Maintains an immutable, append-only chronological record of all incident-related events.
CRITICAL INVARIANT:
- Timeline events are strictly append-only and cannot be rewritten or deleted.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import TimelineEventType
from src.ml.model_incident.incident_schemas import IncidentTimelineRecord, utc_now_iso


class IncidentTimelineEngine:
    """Manages append-only immutable timelines for incidents."""

    def __init__(self):
        self._timeline_events: List[IncidentTimelineRecord] = []

    def record_event(
        self,
        incident_id: str,
        event_type: TimelineEventType,
        description: str,
        source: str = "system",
        actor: str = "operator",
        evidence_ids: Optional[List[str]] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentTimelineRecord:
        """Appends a new immutable timeline event."""
        timeline_id = f"evt-{uuid.uuid4().hex[:8]}"
        event = IncidentTimelineRecord(
            timeline_id=timeline_id,
            incident_id=incident_id,
            event_type=event_type,
            timestamp=timestamp or utc_now_iso(),
            source=source,
            actor=actor,
            description=description,
            evidence_ids=evidence_ids or [],
            immutable=True,
            metadata=metadata or {},
        )
        self._timeline_events.append(event)
        return event

    def get_timeline_for_incident(self, incident_id: str) -> List[IncidentTimelineRecord]:
        """Returns ordered timeline events for a given incident."""
        events = [e for e in self._timeline_events if e.incident_id == incident_id]
        return sorted(events, key=lambda x: x.timestamp)

    def get_all_timeline_events(self) -> List[IncidentTimelineRecord]:
        return list(self._timeline_events)
