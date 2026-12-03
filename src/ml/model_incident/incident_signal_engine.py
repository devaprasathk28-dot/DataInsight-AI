"""
Phase 37: Incident Signal Engine.

Manages upstream signals and raw observations.
CRITICAL INVARIANT:
- Incident Signal != Confirmed Incident.
- A signal cannot automatically substantiate or create an incident without explicit human triage/corroboration.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import IncidentSignalState, IncidentType, IncidentSeverity
from src.ml.model_incident.incident_schemas import IncidentSignalRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class IncidentSignalEngine:
    """Collects and organizes incoming incident signals across model fleets."""

    def __init__(self):
        self._signals: Dict[str, IncidentSignalRecord] = {}

    def ingest_signal(
        self,
        model_id: str,
        signal_type: IncidentType = IncidentType.UNKNOWN,
        source: str = "system",
        observation: str = "",
        fleet_id: Optional[str] = None,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        upstream_risk_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentSignalRecord:
        """Records an incoming incident signal without creating a confirmed incident."""
        signal_id = f"sig-{uuid.uuid4().hex[:8]}"
        ev_ids = evidence_ids or []

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=signal_id,
            upstream_risk_ids=upstream_risk_ids or [],
            creator=source,
            metadata={"observation": observation, "signal_type": signal_type.value if hasattr(signal_type, "value") else str(signal_type)},
        )

        signal = IncidentSignalRecord(
            signal_id=signal_id,
            model_id=model_id,
            fleet_id=fleet_id,
            signal_type=signal_type,
            observed_at=utc_now_iso(),
            source=source,
            observation=observation,
            severity=severity,
            evidence_ids=ev_ids,
            status=IncidentSignalState.NEW,
            provenance=prov,
            metadata=metadata or {},
        )
        self._signals[signal_id] = signal
        return signal

    def record_signal(
        self,
        model_id: str,
        source: str = "system",
        summary: Optional[str] = None,
        observation: Optional[str] = None,
        signal_type: IncidentType = IncidentType.UNKNOWN,
        fleet_id: Optional[str] = None,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        raw_payload: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentSignalRecord:
        """Convenience alias for recording signals with flexible field names."""
        obs = summary or observation or ""
        meta = dict(metadata or {})
        if raw_payload:
            meta["raw_payload"] = raw_payload
        return self.ingest_signal(
            model_id=model_id,
            signal_type=signal_type,
            source=source,
            observation=obs,
            fleet_id=fleet_id,
            severity=severity,
            evidence_ids=evidence_ids,
            metadata=meta,
        )

    def triage_signal(
        self,
        signal_id: str,
        new_status: IncidentSignalState,
        evaluator: str,
        notes: str,
    ) -> Optional[IncidentSignalRecord]:
        """Triages a signal manually. Changing signal state does NOT automatically create an incident."""
        if signal_id not in self._signals:
            return None
        existing = self._signals[signal_id]
        meta = dict(existing.metadata)
        meta["triage_notes"] = notes
        meta["triaged_by"] = evaluator

        updated = existing.model_copy(
            update={
                "status": new_status,
                "metadata": meta,
            }
        )
        self._signals[signal_id] = updated
        return updated

    def get_signal(self, signal_id: str) -> Optional[IncidentSignalRecord]:
        return self._signals.get(signal_id)

    def list_signals(self, model_id: Optional[str] = None) -> List[IncidentSignalRecord]:
        if model_id:
            return [s for s in self._signals.values() if s.model_id == model_id]
        return list(self._signals.values())
