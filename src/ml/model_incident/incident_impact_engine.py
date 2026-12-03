"""
Phase 37: Incident Impact Engine.

Manages domain-specific impact evaluation and affected party records with explicit evidence backing.
CRITICAL INVARIANTS:
- Potential Impact != Confirmed Harm.
- Affected parties must never be inferred purely from model name or schema without verifiable evidence.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import (
    IncidentImpactDomain,
    IncidentImpactStatus,
    IncidentSeverity,
    PartyCertainty,
)
from src.ml.model_incident.incident_schemas import (
    IncidentImpactRecord,
    AffectedPartyRecord,
    utc_now_iso,
)


class IncidentImpactEngine:
    """Evaluates multi-domain operational, organizational, and human impact."""

    def __init__(self):
        self._impacts: Dict[str, IncidentImpactRecord] = {}
        self._parties: Dict[str, AffectedPartyRecord] = {}

    def record_impact(
        self,
        incident_id: str,
        domain: IncidentImpactDomain = IncidentImpactDomain.UNKNOWN,
        status: IncidentImpactStatus = IncidentImpactStatus.POTENTIAL,
        description: str = "",
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        affected_party_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentImpactRecord:
        """Records an impact assessment across an explicit domain."""
        impact_id = f"imp-{uuid.uuid4().hex[:8]}"
        record = IncidentImpactRecord(
            impact_id=impact_id,
            incident_id=incident_id,
            domain=domain,
            status=status,
            description=description,
            evidence_ids=evidence_ids or [],
            affected_party_ids=affected_party_ids or [],
            severity=severity,
            assessed_at=utc_now_iso(),
            metadata=metadata or {},
        )
        self._impacts[impact_id] = record
        return record

    def record_affected_party(
        self,
        incident_id: str,
        domain: Optional[IncidentImpactDomain] = None,
        party_name: Optional[str] = None,
        party_type: Optional[str] = None,
        certainty: PartyCertainty = PartyCertainty.UNKNOWN,
        evidence_ids: Optional[List[str]] = None,
        description: Optional[str] = None,
        impact_description: Optional[str] = None,
        impact_domains: Optional[List[IncidentImpactDomain]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AffectedPartyRecord:
        """Explicitly documents an affected party with required certainty and evidence."""
        party_id = f"pty-{uuid.uuid4().hex[:8]}"
        name = party_name or party_type or "UNKNOWN_PARTY"
        dom = domain or (impact_domains[0] if impact_domains else IncidentImpactDomain.UNKNOWN)
        imp_desc = impact_description or description or ""

        party = AffectedPartyRecord(
            party_id=party_id,
            incident_id=incident_id,
            domain=dom,
            party_name=name,
            certainty=certainty,
            evidence_ids=evidence_ids or [],
            impact_description=imp_desc,
            impact_domains=impact_domains or ([dom] if dom != IncidentImpactDomain.UNKNOWN else []),
            recorded_at=utc_now_iso(),
            metadata=metadata or {},
        )
        self._parties[party_id] = party
        return party

    def get_impacts_for_incident(self, incident_id: str) -> List[IncidentImpactRecord]:
        return [i for i in self._impacts.values() if i.incident_id == incident_id]

    def get_parties_for_incident(self, incident_id: str) -> List[AffectedPartyRecord]:
        return [p for p in self._parties.values() if p.incident_id == incident_id]

    def get_all_impacts(self) -> List[IncidentImpactRecord]:
        return list(self._impacts.values())

    def get_all_parties(self) -> List[AffectedPartyRecord]:
        return list(self._parties.values())
