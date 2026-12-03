"""
Phase 37: Incident Registry.

Authoritative registry of all incidents, managing state transitions, validation, and multi-model querying.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import (
    IncidentState,
    IncidentSeverity,
    IncidentType,
)
from src.ml.model_incident.incident_schemas import IncidentRecord, utc_now_iso
from src.ml.model_incident.incident_store import IncidentStore
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class IncidentRegistry:
    """Authoritative registry for incident records with state machine validation."""

    VALID_TRANSITIONS = {
        IncidentState.DETECTED: {
            IncidentState.REPORTED,
            IncidentState.TRIAGED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.UNKNOWN,
            IncidentState.CLOSED,
            IncidentState.CONFLICTING,
        },
        IncidentState.REPORTED: {
            IncidentState.TRIAGED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.UNKNOWN,
            IncidentState.CLOSED,
            IncidentState.CONFLICTING,
        },
        IncidentState.TRIAGED: {
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.CONTAINED,
            IncidentState.SUBSTANTIATED,
            IncidentState.UNKNOWN,
            IncidentState.CLOSED,
            IncidentState.CONFLICTING,
        },
        IncidentState.UNDER_INVESTIGATION: {
            IncidentState.SUBSTANTIATED,
            IncidentState.CONTAINED,
            IncidentState.UNKNOWN,
            IncidentState.CLOSED,
            IncidentState.CONFLICTING,
        },
        IncidentState.SUBSTANTIATED: {
            IncidentState.CONTAINED,
            IncidentState.RECOVERED,
            IncidentState.CLOSED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.UNKNOWN,
            IncidentState.CONFLICTING,
        },
        IncidentState.CONTAINED: {
            IncidentState.RECOVERED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.CLOSED,
            IncidentState.UNKNOWN,
            IncidentState.CONFLICTING,
        },
        IncidentState.RECOVERED: {
            IncidentState.CLOSED,
            IncidentState.REOPENED,
            IncidentState.UNKNOWN,
            IncidentState.CONFLICTING,
        },
        IncidentState.CLOSED: {
            IncidentState.REOPENED,
            IncidentState.UNKNOWN,
        },
        IncidentState.REOPENED: {
            IncidentState.TRIAGED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.UNKNOWN,
            IncidentState.CLOSED,
        },
        IncidentState.SUPERSEDED: {
            IncidentState.CLOSED,
            IncidentState.UNKNOWN,
        },
        IncidentState.UNKNOWN: {
            IncidentState.DETECTED,
            IncidentState.REPORTED,
            IncidentState.TRIAGED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.CLOSED,
        },
        IncidentState.CONFLICTING: {
            IncidentState.DETECTED,
            IncidentState.REPORTED,
            IncidentState.TRIAGED,
            IncidentState.UNDER_INVESTIGATION,
            IncidentState.CLOSED,
            IncidentState.UNKNOWN,
        },
    }

    def __init__(self, store: Optional[IncidentStore] = None):
        self._store = store or IncidentStore()

    def register_incident(
        self,
        model_id: str,
        incident_type: IncidentType,
        title: str,
        description: str,
        fleet_id: Optional[str] = None,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        status: IncidentState = IncidentState.DETECTED,
        signal_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        risk_ids: Optional[List[str]] = None,
        safety_event_ids: Optional[List[str]] = None,
        impact_ids: Optional[List[str]] = None,
        affected_party_ids: Optional[List[str]] = None,
        finding_ids: Optional[List[str]] = None,
        recommendation_ids: Optional[List[str]] = None,
        review_ids: Optional[List[str]] = None,
        causal_ids: Optional[List[str]] = None,
        harm_ids: Optional[List[str]] = None,
        upstream_lifecycle_ids: Optional[List[str]] = None,
        upstream_change_ids: Optional[List[str]] = None,
        upstream_fleet_ids: Optional[List[str]] = None,
        upstream_governance_ids: Optional[List[str]] = None,
        upstream_risk_ids: Optional[List[str]] = None,
        creator: str = "incident_engineer",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentRecord:
        """Registers a newly discovered incident with cryptographic provenance."""
        incident_id = f"inc-{uuid.uuid4().hex[:8]}"

        type_val = incident_type.value if hasattr(incident_type, "value") else str(incident_type)
        prov = IncidentProvenanceEngine.create_provenance(
            target_id=incident_id,
            upstream_lifecycle_ids=upstream_lifecycle_ids or [],
            upstream_change_ids=upstream_change_ids or [],
            upstream_fleet_ids=upstream_fleet_ids or [],
            upstream_governance_ids=upstream_governance_ids or [],
            upstream_risk_ids=upstream_risk_ids or (risk_ids or []),
            creator=creator,
            metadata={"title": title, "incident_type": type_val},
        )

        record = IncidentRecord(
            incident_id=incident_id,
            model_id=model_id,
            fleet_id=fleet_id,
            incident_type=incident_type,
            title=title,
            description=description,
            detected_at=utc_now_iso(),
            status=status,
            severity=severity,
            signal_ids=signal_ids or [],
            evidence_ids=evidence_ids or [],
            risk_ids=risk_ids or [],
            safety_event_ids=safety_event_ids or [],
            impact_ids=impact_ids or [],
            affected_party_ids=affected_party_ids or [],
            finding_ids=finding_ids or [],
            recommendation_ids=recommendation_ids or [],
            review_ids=review_ids or [],
            causal_ids=causal_ids or [],
            harm_ids=harm_ids or [],
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
            provenance=prov,
            metadata=metadata or {},
        )
        self._store.save_incident(record)
        return record

    def transition_state(
        self,
        incident_id: str,
        new_state: IncidentState,
        actor: str = "system",
        rationale: str = "",
    ) -> IncidentRecord:
        """Transitions an incident to a new state if the transition is valid."""
        incident = self._store.get_incident(incident_id)
        if not incident:
            raise ValueError(f"Incident {incident_id} not found.")

        current_state = incident.status
        allowed = self.VALID_TRANSITIONS.get(current_state, set())
        if new_state not in allowed and new_state != current_state:
            raise ValueError(
                f"Invalid transition from {current_state.value} to {new_state.value}. Allowed: {[s.value for s in allowed]}"
            )

        meta = dict(incident.metadata)
        meta[f"transition_to_{new_state.value}"] = {
            "actor": actor,
            "rationale": rationale,
            "from_state": current_state.value,
            "timestamp": utc_now_iso(),
        }

        updated = incident.model_copy(
            update={
                "status": new_state,
                "updated_at": utc_now_iso(),
                "metadata": meta,
            }
        )
        self._store.save_incident(updated)
        return updated

    def update_incident_relations(
        self,
        incident_id: str,
        evidence_ids: Optional[List[str]] = None,
        impact_ids: Optional[List[str]] = None,
        affected_party_ids: Optional[List[str]] = None,
        investigation_id: Optional[str] = None,
        safety_event_ids: Optional[List[str]] = None,
        finding_ids: Optional[List[str]] = None,
        recommendation_ids: Optional[List[str]] = None,
        review_ids: Optional[List[str]] = None,
        causal_ids: Optional[List[str]] = None,
        harm_ids: Optional[List[str]] = None,
        snapshot_id: Optional[str] = None,
    ) -> IncidentRecord:
        """Updates relationships without modifying core identity or provenance."""
        incident = self._store.get_incident(incident_id)
        if not incident:
            raise ValueError(f"Incident {incident_id} not found.")

        new_ev = list(set((incident.evidence_ids or []) + (evidence_ids or [])))
        new_imp = list(set((incident.impact_ids or []) + (impact_ids or [])))
        new_pty = list(set((incident.affected_party_ids or []) + (affected_party_ids or [])))
        new_sft = list(set((incident.safety_event_ids or []) + (safety_event_ids or [])))
        new_fnd = list(set((incident.finding_ids or []) + (finding_ids or [])))
        new_rec = list(set((incident.recommendation_ids or []) + (recommendation_ids or [])))
        new_rev = list(set((incident.review_ids or []) + (review_ids or [])))
        new_csl = list(set((incident.causal_ids or []) + (causal_ids or [])))
        new_hrm = list(set((incident.harm_ids or []) + (harm_ids or [])))

        updated = incident.model_copy(
            update={
                "evidence_ids": new_ev,
                "impact_ids": new_imp,
                "affected_party_ids": new_pty,
                "safety_event_ids": new_sft,
                "finding_ids": new_fnd,
                "recommendation_ids": new_rec,
                "review_ids": new_rev,
                "causal_ids": new_csl,
                "harm_ids": new_hrm,
                "investigation_id": investigation_id or incident.investigation_id,
                "snapshot_id": snapshot_id or incident.snapshot_id,
                "updated_at": utc_now_iso(),
            }
        )
        self._store.save_incident(updated)
        return updated

    def get_incident(self, incident_id: str) -> Optional[IncidentRecord]:
        return self._store.get_incident(incident_id)

    def list_incidents(
        self,
        model_id: Optional[str] = None,
        fleet_id: Optional[str] = None,
        status: Optional[IncidentState] = None,
    ) -> List[IncidentRecord]:
        all_incidents = self._store.list_incidents()
        res = all_incidents
        if model_id:
            res = [i for i in res if i.model_id == model_id]
        if fleet_id:
            res = [i for i in res if i.fleet_id == fleet_id]
        if status:
            res = [i for i in res if i.status == status]
        return res
