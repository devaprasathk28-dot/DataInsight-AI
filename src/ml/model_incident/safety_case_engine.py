"""
Phase 37: Safety Case Engine.

Constructs and reviews structured, evidence-backed safety arguments.
CRITICAL INVARIANTS:
- A Safety Case is an argument based on explicit claims and evidence, NEVER an unconditional guarantee of absolute safety.
- Assumptions, limitations, and counterevidence must be explicitly recorded.
"""

import uuid
from typing import Dict, Any, List, Optional
from src.ml.model_incident.incident_enums import SafetyCaseStatus
from src.ml.model_incident.incident_schemas import SafetyCaseRecord, utc_now_iso
from src.ml.model_incident.incident_provenance import IncidentProvenanceEngine


class SafetyCaseEngine:
    """Manages safety cases, argumentation structures, and human reviews."""

    def __init__(self):
        self._safety_cases: Dict[str, SafetyCaseRecord] = {}

    def create_safety_case(
        self,
        model_id: str,
        claim: str,
        argument: str,
        evidence_ids: Optional[List[str]] = None,
        assumptions: Optional[List[str]] = None,
        limitations: Optional[List[str]] = None,
        counterevidence: Optional[List[str]] = None,
        confidence: str = "MEDIUM",
        status: SafetyCaseStatus = SafetyCaseStatus.DRAFT,
        creator: str = "safety_engineer",
    ) -> SafetyCaseRecord:
        """Constructs a new structured safety case."""
        case_id = f"sc-{uuid.uuid4().hex[:8]}"
        ev_ids = evidence_ids or []
        asm = assumptions or []
        lim = limitations or []
        cnt = counterevidence or []

        prov = IncidentProvenanceEngine.create_provenance(
            target_id=case_id,
            creator=creator,
            metadata={"claim": claim, "status": status.value},
        )

        record = SafetyCaseRecord(
            safety_case_id=case_id,
            model_id=model_id,
            claim=claim,
            argument=argument,
            evidence_ids=ev_ids,
            assumptions=asm,
            limitations=lim,
            counterevidence=cnt,
            confidence=confidence,
            status=status,
            reviewer=None,
            reviewed_at=None,
            created_at=utc_now_iso(),
            provenance=prov,
        )
        self._safety_cases[case_id] = record
        return record

    def review_safety_case(
        self,
        safety_case_id: str,
        decision: SafetyCaseStatus,
        reviewer: str,
    ) -> Optional[SafetyCaseRecord]:
        """Submits an explicit human review of a safety case."""
        if safety_case_id not in self._safety_cases:
            return None
        existing = self._safety_cases[safety_case_id]
        updated = existing.model_copy(
            update={
                "status": decision,
                "reviewer": reviewer,
                "reviewed_at": utc_now_iso(),
            }
        )
        self._safety_cases[safety_case_id] = updated
        return updated

    def get_safety_cases_for_model(self, model_id: str) -> List[SafetyCaseRecord]:
        return [c for c in self._safety_cases.values() if c.model_id == model_id]

    def get_all_safety_cases(self) -> List[SafetyCaseRecord]:
        return list(self._safety_cases.values())
