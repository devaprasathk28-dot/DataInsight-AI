"""
Phase 37: Incident Investigation Engine.

Manages comprehensive investigation dossiers.
CRITICAL INVARIANTS:
- Investigation != Confirmed Cause.
- INCONCLUSIVE is a completely valid scientific outcome, not a failure.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import InvestigationStatus
from src.ml.model_incident.incident_schemas import IncidentInvestigationRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class IncidentInvestigationEngine:
    """Orchestrates investigation lifecycle, questions, evidence compilation, and limitations."""

    def __init__(self):
        self._investigations: Dict[str, IncidentInvestigationRecord] = {}

    def start_investigation(
        self,
        incident_id: str,
        investigator: str,
        scope: str,
        questions: Optional[List[str]] = None,
        evidence_ids: Optional[List[str]] = None,
        status: InvestigationStatus = InvestigationStatus.ACTIVE,
    ) -> IncidentInvestigationRecord:
        """Initializes a new incident investigation."""
        inv_id = f"inv-{uuid.uuid4().hex[:8]}"
        q_list = questions or []
        ev_list = evidence_ids or []

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=inv_id,
            creator=investigator,
            metadata={"incident_id": incident_id, "scope": scope},
        )

        record = IncidentInvestigationRecord(
            investigation_id=inv_id,
            incident_id=incident_id,
            investigator=investigator,
            started_at=utc_now_iso(),
            completed_at=None,
            scope=scope,
            questions=q_list,
            evidence_ids=ev_list,
            hypotheses=[],
            findings=[],
            causal_assessments=[],
            limitations=[],
            status=status,
            provenance=prov,
        )
        self._investigations[inv_id] = record
        return record

    def update_investigation(
        self,
        investigation_id: str,
        status: Optional[InvestigationStatus] = None,
        add_questions: Optional[List[str]] = None,
        add_evidence_ids: Optional[List[str]] = None,
        add_hypotheses: Optional[List[str]] = None,
        add_findings: Optional[List[str]] = None,
        add_causal_assessments: Optional[List[str]] = None,
        add_limitations: Optional[List[str]] = None,
        completed: bool = False,
    ) -> Optional[IncidentInvestigationRecord]:
        """Updates investigation findings, limitations, or status."""
        if investigation_id not in self._investigations:
            return None
        existing = self._investigations[investigation_id]

        new_q = list(set(existing.questions + (add_questions or [])))
        new_ev = list(set(existing.evidence_ids + (add_evidence_ids or [])))
        new_hyp = list(set(existing.hypotheses + (add_hypotheses or [])))
        new_fin = list(set(existing.findings + (add_findings or [])))
        new_csl = list(set(existing.causal_assessments + (add_causal_assessments or [])))
        new_lim = list(set(existing.limitations + (add_limitations or [])))

        completed_time = utc_now_iso() if completed else existing.completed_at
        new_status = status or existing.status

        updated = existing.model_copy(
            update={
                "questions": new_q,
                "evidence_ids": new_ev,
                "hypotheses": new_hyp,
                "findings": new_fin,
                "causal_assessments": new_csl,
                "limitations": new_lim,
                "status": new_status,
                "completed_at": completed_time,
            }
        )
        self._investigations[investigation_id] = updated
        return updated

    def get_investigation(self, investigation_id: str) -> Optional[IncidentInvestigationRecord]:
        return self._investigations.get(investigation_id)

    def get_investigations_for_incident(self, incident_id: str) -> List[IncidentInvestigationRecord]:
        return [i for i in self._investigations.values() if i.incident_id == incident_id]

    def get_all_investigations(self) -> List[IncidentInvestigationRecord]:
        return list(self._investigations.values())
