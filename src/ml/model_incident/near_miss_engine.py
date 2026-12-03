"""
Phase 37: Near-Miss Engine.

Captures and categorizes near-miss events where harm was avoided or contained before manifestation.
CRITICAL INVARIANTS:
- Near Miss != Harmful Incident.
- Preventive factors must be explicitly captured.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import NearMissState, IncidentImpactDomain
from src.ml.model_incident.incident_schemas import NearMissRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class NearMissEngine:
    """Manages near-miss records, preventative defenses, and risk correlation."""

    def __init__(self):
        self._near_misses: Dict[str, NearMissRecord] = {}

    def record_near_miss(
        self,
        model_id: str,
        title: str,
        description: str,
        preventive_factor: str,
        potential_impact_domains: Optional[List[IncidentImpactDomain]] = None,
        incident_id: Optional[str] = None,
        state: NearMissState = NearMissState.IDENTIFIED,
        evidence_ids: Optional[List[str]] = None,
        creator: str = "monitoring_system",
    ) -> NearMissRecord:
        """Records a near-miss scenario where harm was averted."""
        near_miss_id = f"nms-{uuid.uuid4().hex[:8]}"
        ev_ids = evidence_ids or []
        domains = potential_impact_domains or []

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=near_miss_id,
            creator=creator,
            metadata={"preventive_factor": preventive_factor, "title": title},
        )

        record = NearMissRecord(
            near_miss_id=near_miss_id,
            model_id=model_id,
            incident_id=incident_id,
            title=title,
            description=description,
            state=state,
            evidence_ids=ev_ids,
            potential_impact_domains=domains,
            preventive_factor=preventive_factor,
            recorded_at=utc_now_iso(),
            provenance=prov,
        )
        self._near_misses[near_miss_id] = record
        return record

    def get_near_misses_for_model(self, model_id: str) -> List[NearMissRecord]:
        return [n for n in self._near_misses.values() if n.model_id == model_id]

    def get_all_near_misses(self) -> List[NearMissRecord]:
        return list(self._near_misses.values())
