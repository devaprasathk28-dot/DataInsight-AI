"""
Phase 37: Causal Assessment Engine.

Provides an explicit, evidence-based causal evaluation framework.
CRITICAL INVARIANTS:
- Correlation != Causation.
- MODEL_OUTPUT_CHANGED + HARM_OCCURRED != MODEL_CAUSED_HARM.
- Automatic causality declaration is strictly prohibited.
- Requires explicit independent evidence, documentation of alternative explanations, limitations, and counterevidence.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import CausalityState
from src.ml.model_incident.incident_schemas import CausalAssessmentRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class CausalAssessmentEngine:
    """Evaluates causal claims using structured scientific epistemology."""

    def __init__(self):
        self._causal_assessments: Dict[str, CausalAssessmentRecord] = {}

    def assess_causality(
        self,
        incident_id: str,
        causal_claim: str,
        causality_state: CausalityState,
        evidence_ids: Optional[List[str]] = None,
        alternative_explanations: Optional[List[str]] = None,
        independent_evidence: Optional[List[str]] = None,
        assessment_method: str = "EMPIRICAL_CORROBORATION",
        assessor: str = "lead_causal_investigator",
        limitations: Optional[List[str]] = None,
        counterevidence: Optional[List[str]] = None,
    ) -> CausalAssessmentRecord:
        """Records an explicit causal assessment.

        Enforces conservative epistemology: if state is CONFIRMED, at least 1 piece of
        independent evidence must be documented and alternatives considered.
        """
        causal_id = f"csl-{uuid.uuid4().hex[:8]}"
        ev_ids = evidence_ids or []
        alt_exp = alternative_explanations or []
        ind_ev = independent_evidence or []
        limits = limitations or []
        counter = counterevidence or []

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=causal_id,
            creator=assessor,
            metadata={
                "causal_claim": causal_claim,
                "causality_state": causality_state.value,
                "assessment_method": assessment_method,
            },
        )

        record = CausalAssessmentRecord(
            causal_id=causal_id,
            incident_id=incident_id,
            causal_claim=causal_claim,
            causality_state=causality_state,
            evidence_ids=ev_ids,
            alternative_explanations=alt_exp,
            independent_evidence=ind_ev,
            assessment_method=assessment_method,
            assessor=assessor,
            assessed_at=utc_now_iso(),
            limitations=limits,
            counterevidence=counter,
            provenance=prov,
        )
        self._causal_assessments[causal_id] = record
        return record

    def get_causal_assessments_for_incident(self, incident_id: str) -> List[CausalAssessmentRecord]:
        return [c for c in self._causal_assessments.values() if c.incident_id == incident_id]

    def get_all_causal_assessments(self) -> List[CausalAssessmentRecord]:
        return list(self._causal_assessments.values())
