"""
Phase 37: Safety Event Engine.

Tracks explicit safety events across distinct severity and certainty tiers.
CRITICAL INVARIANTS:
- Safety Concern != Safety Failure.
- Safety Signal != Confirmed Safety Incident.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import SafetyEventState, IncidentSeverity
from src.ml.model_incident.incident_schemas import SafetyEventRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class SafetyEventEngine:
    """Manages safety-specific observations and incident evolutions."""

    def __init__(self):
        self._safety_events: Dict[str, SafetyEventRecord] = {}

    def record_safety_event(
        self,
        model_id: str,
        title: str,
        description: str,
        state: SafetyEventState = SafetyEventState.SAFETY_SIGNAL,
        incident_id: Optional[str] = None,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        safety_domain: str = "GENERAL_SAFETY",
        evidence_ids: Optional[List[str]] = None,
        creator: str = "system",
    ) -> SafetyEventRecord:
        """Registers a safety event with explicit state tracking."""
        safety_event_id = f"sft-{uuid.uuid4().hex[:8]}"
        ev_ids = evidence_ids or []

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=safety_event_id,
            creator=creator,
            metadata={"safety_domain": safety_domain, "state": state.value},
        )

        record = SafetyEventRecord(
            safety_event_id=safety_event_id,
            model_id=model_id,
            incident_id=incident_id,
            title=title,
            description=description,
            state=state,
            evidence_ids=ev_ids,
            severity=severity,
            safety_domain=safety_domain,
            recorded_at=utc_now_iso(),
            provenance=prov,
        )
        self._safety_events[safety_event_id] = record
        return record

    def update_safety_state(
        self,
        safety_event_id: str,
        new_state: SafetyEventState,
        new_severity: Optional[IncidentSeverity] = None,
        add_evidence_ids: Optional[List[str]] = None,
    ) -> Optional[SafetyEventRecord]:
        """Progresses safety state with corroborating evidence."""
        if safety_event_id not in self._safety_events:
            return None
        existing = self._safety_events[safety_event_id]
        ev_ids = list(set(existing.evidence_ids + (add_evidence_ids or [])))
        sev = new_severity or existing.severity

        updated = existing.model_copy(
            update={
                "state": new_state,
                "severity": sev,
                "evidence_ids": ev_ids,
            }
        )
        self._safety_events[safety_event_id] = updated
        return updated

    def get_safety_events_for_model(self, model_id: str) -> List[SafetyEventRecord]:
        return [s for s in self._safety_events.values() if s.model_id == model_id]

    def get_all_safety_events(self) -> List[SafetyEventRecord]:
        return list(self._safety_events.values())
