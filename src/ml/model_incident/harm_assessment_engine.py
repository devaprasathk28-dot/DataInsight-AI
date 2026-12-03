"""
Phase 37: Harm Assessment Engine.

Manages evidence-traceable evaluation of realized, potential, or corroborated harm.
CRITICAL INVARIANTS:
- Incident != Harm
- Potential Harm != Observed Harm
- Observed Harm != Model-Caused Harm
- Absence of Evidence != Absence of Harm
- Never declare harm without verifiable empirical evidence.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import HarmState, IncidentSeverity, CausalityState, IncidentImpactDomain
from src.ml.model_incident.incident_schemas import HarmAssessmentRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class HarmAssessmentEngine:
    """Evaluates and records empirical harm assessments."""

    def __init__(self):
        self._harm_assessments: Dict[str, HarmAssessmentRecord] = {}

    def assess_harm(
        self,
        incident_id: str,
        description: str,
        harm_type: Optional[str] = None,
        harm_domain: Optional[IncidentImpactDomain] = None,
        state: Optional[HarmState] = None,
        harm_state: Optional[HarmState] = None,
        observed: bool = False,
        severity: IncidentSeverity = IncidentSeverity.UNKNOWN,
        affected_party_ids: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        confidence: str = "MEDIUM",
        causal_status: CausalityState = CausalityState.NOT_ASSESSED,
        assessor: str = "safety_team",
    ) -> HarmAssessmentRecord:
        """Records an explicit harm evaluation."""
        harm_id = f"hrm-{uuid.uuid4().hex[:8]}"
        ev_ids = evidence_ids or []
        party_ids = affected_party_ids or []
        st = harm_state or state or HarmState.UNKNOWN
        htype = harm_type or (harm_domain.value if harm_domain else "GENERAL_HARM")
        is_obs = observed or (st in (HarmState.OBSERVED, HarmState.CORROBORATED, HarmState.CONFIRMED))

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=harm_id,
            creator=assessor,
            metadata={"harm_type": htype, "state": st.value},
        )

        record = HarmAssessmentRecord(
            harm_id=harm_id,
            incident_id=incident_id,
            harm_type=htype,
            description=description,
            affected_party_ids=party_ids,
            observed=is_obs,
            state=st,
            severity=severity,
            evidence_ids=ev_ids,
            confidence=confidence,
            causal_status=causal_status,
            assessor=assessor,
            assessed_at=utc_now_iso(),
            provenance=prov,
        )
        self._harm_assessments[harm_id] = record
        return record

    def get_harm_assessments_for_incident(self, incident_id: str) -> List[HarmAssessmentRecord]:
        return [h for h in self._harm_assessments.values() if h.incident_id == incident_id]

    def get_all_harm_assessments(self) -> List[HarmAssessmentRecord]:
        return list(self._harm_assessments.values())
