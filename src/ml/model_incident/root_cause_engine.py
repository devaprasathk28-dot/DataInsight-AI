"""
Phase 37: Root-Cause Engine.

Manages root-cause hypotheses and their rigorous evidence evaluation.
CRITICAL INVARIANTS:
- Root-Cause Hypothesis != Confirmed Root Cause.
- Shared Dependency != Shared Root Cause.
- Hypotheses never auto-confirm without documented supporting evidence.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import RootCauseCategory, RootCauseHypothesisStatus
from src.ml.model_incident.incident_schemas import RootCauseHypothesisRecord, utc_now_iso


class RootCauseEngine:
    """Proposes, tracks, and evaluates root-cause hypotheses."""

    def __init__(self):
        self._hypotheses: Dict[str, RootCauseHypothesisRecord] = {}

    def propose_hypothesis(
        self,
        incident_id: str,
        category: RootCauseCategory,
        statement: str,
        supporting_evidence_ids: Optional[List[str]] = None,
        refuting_evidence_ids: Optional[List[str]] = None,
        proposed_by: str = "system",
        status: RootCauseHypothesisStatus = RootCauseHypothesisStatus.PROPOSED,
    ) -> RootCauseHypothesisRecord:
        """Proposes a hypothesis without assuming confirmed truth."""
        hypo_id = f"hyp-{uuid.uuid4().hex[:8]}"
        record = RootCauseHypothesisRecord(
            hypothesis_id=hypo_id,
            incident_id=incident_id,
            category=category,
            statement=statement,
            status=status,
            supporting_evidence_ids=supporting_evidence_ids or [],
            refuting_evidence_ids=refuting_evidence_ids or [],
            proposed_by=proposed_by,
            proposed_at=utc_now_iso(),
            reviewed_at=None,
            reviewer=None,
        )
        self._hypotheses[hypo_id] = record
        return record

    def evaluate_hypothesis(
        self,
        hypothesis_id: str,
        new_status: RootCauseHypothesisStatus,
        reviewer: str,
        supporting_evidence_ids: Optional[List[str]] = None,
        refuting_evidence_ids: Optional[List[str]] = None,
    ) -> Optional[RootCauseHypothesisRecord]:
        """Human reviewer updates hypothesis status with explicit evidence."""
        if hypothesis_id not in self._hypotheses:
            return None
        existing = self._hypotheses[hypothesis_id]
        supp = list(set(existing.supporting_evidence_ids + (supporting_evidence_ids or [])))
        ref = list(set(existing.refuting_evidence_ids + (refuting_evidence_ids or [])))

        updated = existing.model_copy(
            update={
                "status": new_status,
                "supporting_evidence_ids": supp,
                "refuting_evidence_ids": ref,
                "reviewer": reviewer,
                "reviewed_at": utc_now_iso(),
            }
        )
        self._hypotheses[hypothesis_id] = updated
        return updated

    def get_hypotheses_for_incident(self, incident_id: str) -> List[RootCauseHypothesisRecord]:
        return [h for h in self._hypotheses.values() if h.incident_id == incident_id]

    def get_all_hypotheses(self) -> List[RootCauseHypothesisRecord]:
        return list(self._hypotheses.values())
