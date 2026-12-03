"""
Phase 37: Incident Evidence Engine.

Manages empirical, verifiable, and structured evidence supporting incident records,
harm claims, timeline events, and causal hypotheses.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import IncidentEvidenceType, IncidentEvidenceStrength
from src.ml.model_incident.incident_schemas import IncidentEvidenceRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class IncidentEvidenceEngine:
    """Ingests, indexes, and retrieves immutable incident evidence records."""

    def __init__(self):
        self._evidence_store: Dict[str, IncidentEvidenceRecord] = {}

    def record_evidence(
        self,
        incident_id: Optional[str],
        evidence_type: IncidentEvidenceType,
        strength: IncidentEvidenceStrength,
        source: str,
        description: str,
        payload: Optional[Dict[str, Any]] = None,
        observed_at: Optional[str] = None,
        creator: str = "system",
    ) -> IncidentEvidenceRecord:
        """Registers a new immutable evidence item with cryptographic provenance."""
        evidence_id = f"evi-inc-{uuid.uuid4().hex[:8]}"
        obs_time = observed_at or utc_now_iso()
        data_payload = payload or {}

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=evidence_id,
            creator=creator,
            metadata={"source": source, "evidence_type": evidence_type.value},
        )

        record = IncidentEvidenceRecord(
            evidence_id=evidence_id,
            incident_id=incident_id,
            evidence_type=evidence_type,
            strength=strength,
            source=source,
            description=description,
            payload=data_payload,
            observed_at=obs_time,
            recorded_at=utc_now_iso(),
            provenance=prov,
        )
        self._evidence_store[evidence_id] = record
        return record

    def get_evidence(self, evidence_id: str) -> Optional[IncidentEvidenceRecord]:
        return self._evidence_store.get(evidence_id)

    def list_evidence_for_incident(self, incident_id: str) -> List[IncidentEvidenceRecord]:
        return [e for e in self._evidence_store.values() if e.incident_id == incident_id]

    def list_all_evidence(self) -> List[IncidentEvidenceRecord]:
        return list(self._evidence_store.values())
